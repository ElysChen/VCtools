"""Linux shell and trusted Blender tool execution."""
import ast
import difflib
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

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def child(cmd,seconds,env,cwd,*,group=True):
    proc=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL,start_new_session=group)
    try:
        data=proc.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired as exc:
        try:
            if group: os.killpg(proc.pid,signal.SIGKILL)
            else: proc.kill()
        except ProcessLookupError: pass
        # communicate() after SIGKILL includes bytes received before the timeout.
        exc.output = proc.communicate()[0] or exc.output
        raise
    return proc.returncode,data.decode('utf-8','replace')


# Each model command runs in a new shell. Only the shell's own working files
# persist between invocations. The child receives an explicit environment.
def _shell():
    import resource
    for kind, limit in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 8 << 20),
                        (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_CPU, 90),
                        (resource.RLIMIT_NPROC, 512), (resource.RLIMIT_NOFILE, 256)):
        hard = resource.getrlimit(kind)[1]
        resource.setrlimit(kind, (min(limit, hard) if hard >= 0 else limit,) * 2)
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


class SceneCheckpoint:
    """One verified preview per task, outside the model's shell working directory."""

    def __init__(self, workspace):
        self.path = Path(workspace) / 'last_good_scene.py'
        self.sha256 = None

    def save(self, body, report):
        if hashlib.sha256(body).hexdigest() != report['script_sha256']:
            raise ValueError('Preview source digest mismatch')
        self._replace(self.path, body)
        self.sha256 = report['script_sha256']

    def restore(self):
        if self.sha256 is None:
            raise ValueError('No successful main.py preview to restore.')
        body = _read_script(self.path)
        if hashlib.sha256(body).hexdigest() != self.sha256:
            raise ValueError('Recovery copy changed. Current main.py was left untouched.')
        self._replace(self.path.with_name('main.py'), body)

    @staticmethod
    def _replace(path, body):
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(body)
            staged.replace(path)


def _edit_feedback(original, updated):
    """Summarize the net change across the entire shell invocation."""
    old = original.splitlines(keepends=True)
    new = updated.splitlines(keepends=True)
    delta = len(new) - len(old)
    lines = [f'Line offset: {delta:+d}', f'Current file length: {len(new)}']
    if delta:
        lines.append('Line numbers may have shifted. Use nl -ba main.py START END to recheck.')
    # Skip shared edges before diffing. Avoid quadratic work on large rewrites.
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    a, b = len(old), len(new)
    while a > start and b > start and old[a-1] == new[b-1]:
        a -= 1
        b -= 1
    if max(a, b) - start > 2000:
        lines.append(f'Large rewrite: showing excerpts starting at line {start+1}.')
        changes = [('replace', 0, a-start, 0, b-start)]
    else:
        changes = difflib.SequenceMatcher(None, old[start:a], new[start:b], autojunk=False).get_opcodes()
    lines.append('main.py (- old, + new):')
    remaining = 12
    for kind, i, j, k, l in changes:
        if kind == 'equal':
            continue
        if remaining < 2:
            lines.append('... additional changes omitted')
            break
        for sign, rows, left, right in (('-', old, i, j), ('+', new, k, l)):
            count = min(4, right - left, remaining - int(sign == '-' and l > k))
            for index in range(start + left, start + left + count):
                text = rows[index].rstrip(b'\r\n').decode('utf-8')
                if len(text) > 140:
                    text = text[:100] + ' ... ' + text[-35:]
                lines.append(f'{sign}{index+1}: {text}')
            if right - left > count:
                lines.append(f'{sign} ... {right-left-count} more lines')
            remaining -= count
    return '\n'.join(lines).replace('<MSWEA_MULTIMODAL_CONTENT>', '[escaped tag]')


def _tool(request, work, wd, harness, seconds, checkpoint):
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
        if checkpoint is not None and name == 'main.py' and rc == 0 and detail.get('ok'):
            # Use the bytes actually rendered, even if the same shell edits main.py later.
            checkpoint.save(body, detail)
        return rc, out, detail


def _run_shell(command, wd, work, harness, timeout, checkpoint):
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
        args = [sys.executable, '-IB', str(Path(__file__).resolve())]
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
                    rc, out, report = _tool(line[:-1].decode(), work, wd, harness, remaining(), checkpoint)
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


def allowed_command(command, wd, harness, timeout, *, checkpoint=None):
    """Execute the command approved by GuardedAgent in a fresh Bash process."""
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
    rc, out, detail = _run_shell(command, wd, work, harness, timeout, checkpoint)
    if script.is_symlink():
        raise ValueError('Invalid main.py')
    if script.exists():
        updated = _read_script(script)
        if updated != original:
            main.write_bytes(updated)
    else:
        updated = None
        main.unlink(missing_ok=True)
    # Preserve the exit status, including failed checks after a successful edit.
    if original is not None and updated != original:
        if updated is None:
            out += '\nWARNING: main.py was removed.'
        else:
            out += '\n' + _edit_feedback(original, updated)
    elif original is not None and re.search(
            r'(?:^|[;&|])\s*sed\s+-i\b[^\n;&|]*\bmain\.py\b', command, re.M):
        out += '\nWARNING: main.py was not changed. Check the target text or line numbers.'
    return rc, out, detail


if __name__ == '__main__':
    _shell()
