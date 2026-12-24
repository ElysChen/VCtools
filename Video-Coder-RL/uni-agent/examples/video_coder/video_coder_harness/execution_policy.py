"""Only deterministic file operations and fixed tools are exposed to the model."""
import ast
import ctypes as ct
import errno
import os
import re
import shlex
import hashlib
import json
import signal
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
ALLOWED={'vc_tools','bpy','bmesh','mathutils','mathutils.geometry','mathutils.noise','mathutils.bvhtree','mathutils.kdtree','bpy_extras.object_utils','math','random','itertools','functools','collections','colorsys','statistics','array','bisect','operator','string','re','time','copy'}
RENDER={'engine','frame_start','frame_end','frame_step','fps','fps_base','resolution_percentage','resolution_x','resolution_y','filepath','file_format','device','use_denoising','denoising_use_gpu','denoiser'}
def policy_errors(tree):
    errors=[]
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            mods=[s.name for s in n.names] if isinstance(n,ast.Import) else [n.module]
            if 'vc_tools' in mods and not (isinstance(n,ast.Import) and len(n.names)==1 and n.names[0].asname=='vc'):
                errors.append('Use import vc_tools as vc')
            if getattr(n,'level',0) or any(m not in ALLOWED for m in mods):
                errors.append('Unsupported import: '+str(mods))
        if isinstance(n,ast.Attribute):
            if n.attr.startswith('__') or n.attr in {'load','libraries','handlers','user_resource','save_render','open_mainfile','read_factory_settings','save_as_mainfile'}:
                errors.append('Restricted attribute '+n.attr)
            if isinstance(n.ctx,ast.Store) and n.attr in RENDER:
                errors.append('Harness controls '+n.attr)
        if isinstance(n,ast.Call):
            if isinstance(n.func,ast.Name) and n.func.id in {'open','exec','eval','compile','__import__','breakpoint','input','globals','locals'}:
                errors.append('Restricted call '+n.func.id)
            if isinstance(n.func,ast.Attribute) and n.func.attr in {'render','opengl','quit_blender','save','write','read','save_as_mainfile'}:
                errors.append('Harness owns rendering and files: '+n.func.attr)
    return sorted(set(errors))

def restrict_files(read,write):
    """Linux x86_64 Landlock. Fail closed on unsupported hosts."""
    lib=ct.CDLL(None,use_errno=True)
    def ok(v):
        if v<0:
            e=ct.get_errno()
            raise OSError(e,os.strerror(e))
        return v
    assert os.uname().machine=='x86_64'
    abi=ok(lib.syscall(444,0,0,1))
    rights=(1<<min(15,12+abi))-1
    mask=ct.c_uint64(rights)
    fd=ok(lib.syscall(444,ct.byref(mask),8,0))
    class Rule(ct.Structure):
        _pack_=1
        _fields_=[('allow',ct.c_uint64),('parent',ct.c_int)]
    try:
        for paths,bits in [(read,13),(write,rights)]:
            for item in set(map(Path,paths)):
                if not item.exists(): continue
                d=os.open(item,os.O_PATH|os.O_CLOEXEC)
                try:
                    allowed=bits if item.is_dir() else (bits & (7 | (1<<14)))
                    rule=Rule(allowed,d)
                    ok(lib.syscall(445,fd,1,ct.byref(rule),0))
                finally: os.close(d)
        ok(lib.prctl(38,1,0,0,0))
        ok(lib.syscall(446,fd,0))
    finally: os.close(fd)

def isolate(read,write):
    sec=ct.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype=ct.c_void_p
    ctx=ct.c_void_p(sec.seccomp_init(0x7fff0000))
    if not ctx: raise RuntimeError('seccomp unavailable')
    for name in 'socket connect bind listen accept accept4 sendto sendmsg sendmmsg ptrace process_vm_readv process_vm_writev io_uring_setup'.split():
        num=sec.seccomp_syscall_resolve_name(name.encode())
        if num<0 or sec.seccomp_rule_add(ctx,0x50000|errno.EPERM,num,0):
            raise RuntimeError('cannot install network restrictions')
    restrict_files([*read,sys.prefix,'/usr/lib','/usr/share','/lib','/lib64','/etc/ld.so.cache','/etc/localtime','/etc/fonts','/sys/devices/system/cpu','/proc/cpuinfo','/proc/meminfo','/dev/urandom','/dev/random'],[*write,'/dev/null'])
    if sec.seccomp_load(ctx): raise RuntimeError('cannot isolate process')
    sec.seccomp_release(ctx)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def child(cmd,seconds,env,cwd,*,group=True):
    proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL,start_new_session=group)
    try:
        data=proc.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        try:
            if group: os.killpg(proc.pid,signal.SIGKILL)
            else: proc.kill()
        except ProcessLookupError: pass
        proc.communicate()
        raise
    return proc.returncode,data.decode('utf-8','replace')

def allowed_command(command,wd,harness,timeout):
    """Dispatch fixed argv. No untrusted shell text is evaluated."""
    wd=Path(wd)
    p=wd/'main.py'
    if p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink!=1)): raise ValueError('Invalid main.py')
    cmd=command.strip()
    doc=re.fullmatch(r"cat\s+(?:(>>?)\s*main\.py\s*)?<<\s*['\"]?(\w+)['\"]?\s*(?:(>>?)\s*main\.py)?[ \t]*\n(.*)\n\2",cmd,re.S)
    if doc and bool(doc[1])!=bool(doc[3]):
        body=doc[4]+'\n'
        if (doc[1] or doc[3])=='>>' and p.exists(): body=p.read_text()+body
        if len(body.encode())>200000: raise ValueError('main.py exceeds 200000 bytes')
        p.write_text(body)
        return 0,'Saved main.py (%d lines)'%len(body.splitlines()),{}
    a=shlex.split(cmd)
    if a[:1] == ['vc_help']:
        from video_coder_harness.tool_help import guide
        return 0, guide(a[1:], reconstruction=harness.get('reconstruction', False)), {}
    if a in (['pwd'],['ls'],['ls','-la']): return 0,'./main.py' if p.exists() else 'Empty task directory',{}
    if not p.is_file(): raise ValueError("No main.py. Send only cat > main.py <<'EOF' followed by a newline, Python source, then EOF alone on the last line. Wait for Saved main.py.")
    if len(a)==5 and a[:3]==['nl','-ba','main.py']:
        if not all(re.fullmatch(r'[0-9]{1,10}',v) for v in a[3:]):
            raise ValueError('Use nl -ba main.py START END with positive line numbers')
        start,end=map(int,a[3:])
        lines=p.read_text().splitlines()
        if not 1<=start<=end or start>len(lines):
            raise ValueError('Invalid line range for main.py')
        return 0,'\n'.join(f'{i:5} {ln}' for i,ln in enumerate(lines[start-1:end],start)),{}
    if a in (['cat','main.py'],['nl','-ba','main.py'],['wc','-l','main.py']):
        txt=p.read_text()
        if a[0]=='nl': txt='\n'.join(f'{i:5} {ln}' for i,ln in enumerate(txt.splitlines(),1))
        if a[0]=='wc': txt=str(len(txt.splitlines()))
        return 0,txt,{}
    if len(a)==4 and a[0]=='sed' and a[3]=='main.py':
        lines=p.read_text().splitlines(True)
        match=re.fullmatch(r'(\d+),(\d+)p',a[2])
        if match and a[1]=='-n':
            return 0,''.join(lines[int(match[1])-1:int(match[2])]),{}
        if a[1]=='-i':
            change = re.fullmatch(r'(?:(\d+)(?:,(\d+))?)?s/((?:\\.|[^/\\\n])+)/((?:\\.|[^/\\\n])*)/(g?)', a[2])
            edit = re.fullmatch(r'(\d+)(?:,(\d+))?([dcai])(.*)', a[2], re.S)
            match = change or edit
            if not match:
                raise ValueError("Use sed -i '18s/old/new/' main.py (literal, optional g), or 18cTEXT, 18aTEXT, 18iTEXT, 18d.")
            start = int(match[1] or 1)
            end = int(match[2] or match[1] or len(lines))
            if not 1<=start<=end<=len(lines):
                raise ValueError(f'Use line numbers 1..{len(lines)}. Inspect with nl -ba main.py.')
            before=len(lines)
            removed = end-start+1
            if change:
                old, new = (re.sub(r'\\([/\\\[\]])', r'\1', value) for value in change.group(3,4))
                count = -1 if change[5] else 1
                matches = sum(line.count(old) if change[5] else int(old in line) for line in lines[start-1:end])
                if not matches:
                    raise ValueError('No literal match. Check spelling and spaces with nl -ba main.py.')
                if len(new)-len(old)>0 and matches*(len(new)-len(old))>200000:
                    raise ValueError('main.py exceeds 200000 bytes')
                lines[start-1:end] = [line.replace(old, new, count) for line in lines[start-1:end]]
            else:
                operation, text = edit.group(3,4)
                text = text.removeprefix(chr(92)).removeprefix('\n')
                if operation == 'd' and text:
                    raise ValueError("Delete with sed -i '10,12d' main.py only.")
                if operation in ('a','i'):
                    if edit[2]:
                        raise ValueError('Use a single line number for a or i.')
                    removed = 0
                    lines.insert(start if operation == 'a' else start-1, text+'\n')
                else:
                    lines[start-1:end]=[] if operation=='d' else [text+'\n']
            body=''.join(lines)
            if len(body.encode())>200000: raise ValueError('too long')
            after=len(body.splitlines())
            delta=after-before
            p.write_text(body)
            report=(f'Edited main.py\nOriginal range: {start}-{end}\nRemoved lines: {removed}\n'
                    f'Inserted lines: {removed+delta}\nLine offset: {delta:+d}\nCurrent file length: {after}')
            return 0,report,{}
    preview_tool='render_first_frame' if harness.get('reconstruction') else 'run_blender'
    if a not in (['check_script','main.py'],[preview_tool,'main.py']):
        raise ValueError("One command per turn. Inspect: nl -ba main.py 1 20. Edit: sed -i '10s/old/new/' main.py. No head, grep, pipes, ; or &&. Check and render separately.")
    if a[0]=='render_first_frame':
        a[0]='run_blender'
    env={'PATH':str(Path(sys.executable).parent)+':/usr/bin:/bin','VCSFT_PYTHON':sys.executable,
         'VCSFT_HARNESS':json.dumps(harness),'LANG':'C.UTF-8','PYTHONSAFEPATH':'1','PYTHONNOUSERSITE':'1',
         'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':os.environ['TMPDIR'],'HOME':os.environ['HOME']}
    # The shell wrappers execute trusted modules only, with no user-controlled argv beyond main.py.
    rc,out=child([str(ROOT/'bin'/a[0]),'main.py'],timeout,env,wd)
    detail={}
    if a[0]=='run_blender' and out.startswith('VC_REPORT '):
        header,out=out.split('\n',1)
        detail=json.loads(header[10:])
    return rc,out,detail
