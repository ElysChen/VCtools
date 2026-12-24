"""Isolated Linux shell and trusted Blender tool execution."""
import ast
import ctypes as ct
import errno
import os
import re
import socket
import stat
import tempfile
import time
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

def isolate(read,write,*,shell=False):
    sec=ct.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype=ct.c_void_p
    ctx=ct.c_void_p(sec.seccomp_init(0x7fff0000))
    if not ctx: raise RuntimeError('seccomp unavailable')
    denied = 'socket connect bind listen accept accept4 sendto sendmsg sendmmsg ptrace process_vm_readv process_vm_writev io_uring_setup'.split()
    if shell:
        # Landlock ABI 1 does not mediate path truncation or metadata updates.
        denied += ('truncate chmod fchmodat chown lchown fchownat utime utimes futimesat utimensat '
                   'setxattr lsetxattr removexattr lremovexattr mount umount2 unshare setns '
                   'keyctl add_key request_key setsid setpgid').split()
    for name in denied:
        num=sec.seccomp_syscall_resolve_name(name.encode())
        if num<0 or sec.seccomp_rule_add(ctx,0x50000|errno.EPERM,num,0):
            raise RuntimeError('cannot install network restrictions')
    if not shell: read=[*read,sys.prefix]
    restrict_files([*read,'/usr/lib','/usr/share','/lib','/lib64','/etc/ld.so.cache','/etc/localtime','/etc/fonts','/sys/devices/system/cpu','/proc/cpuinfo','/proc/meminfo','/dev/urandom','/dev/random'],[*write,'/dev/null'])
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


# Each model command runs in a new shell. Only the shell's own working files
# survive. The trusted harness, inputs, logs, previews and key stay outside.
def _shell():
    import resource
    for kind, limit in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 8 << 20),
                        (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_CPU, 90),
                        (resource.RLIMIT_NPROC, 512), (resource.RLIMIT_NOFILE, 256)):
        hard = resource.getrlimit(kind)[1]
        resource.setrlimit(kind, (min(limit, hard) if hard >= 0 else limit,) * 2)
    isolate(['/bin', '/usr/bin'], [Path.cwd()], shell=True)
    os.execv('/bin/bash', ['bash', '--noprofile', '--norc', '-s'])


def _prelude(fd):
    # An inherited socket is the only channel for the two trusted helpers.
    # Never interpret shell stdout as a preview report or an image.
    return r"""
_vc_tool() {
    local rc count text
    if (( $# > 2 )); then printf 'Expected one local .py file\n' >&2; return 2; fi
    printf '%s\t%s\n' "$1" "$2" >&@FD@ || return 1
    IFS=' ' read -r -u @FD@ rc count || return 1
    if ((count)); then
        LC_ALL=C IFS= read -r -N "$count" -u @FD@ text || return 1
        printf '%s' "$text"
    fi
    return "$rc"
}
nl() {
    if [[ $# == 4 && $1 == -ba && $2 == main.py && $3 =~ ^[1-9][0-9]*$ && $4 =~ ^[1-9][0-9]*$ ]]; then
        command nl -ba main.py | sed -n "${3},${4}p"
    else
        command nl "$@"
    fi
}
check_script() { _vc_tool check_script "$@"; }
run_blender() { _vc_tool run_blender "$@"; }
""".replace('@FD@', str(fd))


def _read_script(path):
    """Read a bounded regular file, even if the shell changes it concurrently."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Expected an ordinary script file')
        body = stream.read(200001)
    if len(body) > 200000:
        raise ValueError('Script exceeds 200000 bytes')
    body.decode('utf-8')
    return body


def _tool(request, work, wd, harness, seconds):
    """Only run the fixed project tools, on a private snapshot of the script."""
    tool, _, name = request.partition('\t')
    name = name.removeprefix('./') or 'main.py'
    if tool not in ('check_script', 'run_blender') or not re.fullmatch(r'[\w.-]+\.py', name):
        return 2, 'Expected check_script or run_blender with a local .py file\n', {}
    try:
        body = _read_script(work / name)
    except (ValueError, OSError):
        return 1, 'Missing or invalid script file\n', {}
    env = {'PATH':'/usr/bin:/bin', 'VCSFT_HARNESS':json.dumps(harness),
           'LANG':'C.UTF-8', 'PYTHONDONTWRITEBYTECODE':'1'}
    with tempfile.TemporaryDirectory(dir=wd) as tmp:
        (Path(tmp) / name).write_bytes(body)
        rc, out = child([str(ROOT/'bin'/tool), name], seconds, env, tmp)
        if tool != 'run_blender' or not out.startswith('VC_REPORT '):
            return rc, out, {}
        header, out = out.split('\n', 1)
        detail = json.loads(header[10:])
        rel = detail['directory']
        if not re.fullmatch(r'previews/[a-f0-9]{12}', rel):
            raise ValueError('Invalid preview directory')
        destination = wd / rel
        destination.parent.mkdir(exist_ok=True)
        (Path(tmp) / rel).rename(destination)
        detail['script'] = name
        return rc, out, detail


def _run_shell(command, wd, work, harness, timeout):
    deadline = time.monotonic() + timeout
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired('bash', timeout)
        return left

    env = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', HOME=str(work), TMPDIR=str(work))
    server, client = socket.socketpair()
    with server, client, tempfile.TemporaryFile(dir=wd) as log, tempfile.TemporaryFile(dir=wd) as source:
        if '\0' in command:
            raise ValueError('Invalid NUL in command')
        fd = client.fileno()
        source.write((_prelude(fd) + '{\n' + command + '\n} </dev/null\n').encode())
        source.seek(0)
        args = ['/usr/bin/unshare', '-Urnpf', '--kill-child=KILL',
                '/usr/bin/setpriv', '--bounding-set=-all', '--no-new-privs',
                sys.executable, '-IB', str(Path(__file__).resolve())]
        proc = subprocess.Popen(args, cwd=work, pass_fds=(fd,), env=env, stdin=source,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        client.close()
        detail, images = {}, ''
        try:
            with server.makefile('rb') as requests:
                while True:
                    server.settimeout(remaining())
                    line = requests.readline(1024)
                    if not line:
                        break
                    if not line.endswith(b'\n'):
                        raise ValueError('Invalid tool request')
                    rc, out, report = _tool(line[:-1].decode(), work, wd, harness, remaining())
                    if report:
                        detail = report
                        out, marker, data = out.partition('rendered frames (preview):')
                        images = marker + data
                    payload = out.replace('\0', '').encode()
                    server.settimeout(remaining())
                    server.sendall(f'{rc} {len(payload)}\n'.encode() + payload)
            rc = proc.wait(timeout=remaining())
        except TimeoutError:
            raise subprocess.TimeoutExpired('bash', timeout) from None
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        log.seek(0)
        text = log.read().decode('utf-8', 'replace').replace('<MSWEA_MULTIMODAL_CONTENT>', '[escaped tag]')
        return rc, text + images, detail


def allowed_command(command, wd, harness, timeout):
    """Execute the command approved by GuardedAgent in an isolated system shell."""
    wd = Path(wd)
    main = wd / 'main.py'
    work = wd / '.shell'
    work.mkdir(mode=0o700, exist_ok=True)
    if work.resolve() != work.absolute() or main.is_symlink():
        raise ValueError('Invalid task directory or main.py')
    script = work / 'main.py'
    if script.is_dir() and not script.is_symlink():
        raise ValueError('Invalid main.py directory')
    script.unlink(missing_ok=True)
    original = _read_script(main) if main.exists() else None
    if original is not None:
        script.write_bytes(original)
    result = _run_shell(command, wd, work, harness, timeout)
    if script.is_symlink():
        raise ValueError('Invalid main.py')
    if script.exists():
        updated = _read_script(script)
        if updated != original:
            main.write_bytes(updated)
        # Keep v2 editing feedback outside the shell, never in a pipeline.
        if original is not None and result[0] == 0 and re.match(r'^\s*sed\s+-i\b', command):
            lines = len(updated.splitlines())
            delta = lines - len(original.splitlines())
            report = f'Line offset: {delta:+d}\nCurrent file length: {lines}'
            result = (0, result[1] + '\n' + report, result[2])
    else:
        main.unlink(missing_ok=True)
    return result


if __name__ == '__main__':
    _shell()
