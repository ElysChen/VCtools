"""mini-swe-agent DefaultAgent with two guards for clean trajectories.

- Repetition: consecutive near-identical commands with the same result first get a warning appended to their
  output, and the run stops (exit status RepeatedActions) if the agent keeps repeating.
- Harness boundary: commands that inspect the harness (VCSFT_* variables, the implementation of check_script /
  run_blender, the bpy installation) or write outside the task directory are not executed; the agent gets a
  BLOCKED message instead. Blocked commands are counted so such trajectories can be left out of SFT data.
"""

import difflib
import re
import shlex
from collections import deque

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import LimitsExceeded

import os,time,json,subprocess,hashlib
from pathlib import Path
from minisweagent import __version__
from minisweagent.exceptions import Submitted
from video_coder_harness.execution_policy import digest,allowed_command
from video_coder_harness.artifact_versions import versions,library_digest
from video_coder_harness.turn_budget import state_for,correction,reconstruction_focus
LIB_VERSION=library_digest()
REV=hashlib.sha256(LIB_VERSION.encode()+b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()

def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items() if k.lower() not in {'api_key','authorization','token','password','secret','encrypted_content'}}
    if isinstance(data,list): return [clean(v) for v in data]
    if isinstance(data,str):
        for k in ('OPENAI_API_KEY','GPT_API_KEY','QWEN_API_KEY'):
            secret=os.getenv(k)
            if secret: data=data.replace(secret,'[redacted]')
    return data

TOOLS = ("run_blender", "check_script", "render_first_frame")
# Shell-level rules: applied to the command with here-document bodies removed, so the Python written into main.py
# (comments like "frame -> /tmp", "x > 0") is not mistaken for shell redirections or commands.
_INSPECT = re.compile(rf"^\s*(?:sudo\s+)?(?:type|which|command\s+-v|cat|less|more|head|tail|sed|awk|file|readlink|"
                      rf"realpath|ls|stat|strings|od|xxd)\b[^;&|]*\b({'|'.join(TOOLS)})\b")
_ENV_CMD = re.compile(r"(?m)(?:^|[;&|(]|\$\()\s*(?:env|printenv|set|export\s+-p|declare\s+-[px])\s*(?:$|[|;&>)])")
# writes to an absolute path (redirection, tee, cp/mv/ln target, mkdir/touch), except /dev/null and /dev/std*
_ABS_WRITE = re.compile(r"(?:(?<![0-9&<])>>?|\btee(?:\s+-a)?|\b(?:mkdir|touch)(?:\s+-p)?)\s*['\"]?"
                        r"(/(?!dev/(?:null|stdout|stderr)\b)[^\s'\";|&]*)")
_ABS_TARGET = re.compile(r"\b(?:cp|mv|ln|install|rsync)\b[^\n;|&]*\s['\"]?(/(?!dev/null\b)[^\s'\";|&]+)['\"]?\s*(?:$|[;|&\n])")
# Whole-text rules (here-document bodies included, so `python3 - <<EOF ... open(...)` is covered too):
# harness variables and locations that hold credentials or lie outside the task directory.
_HARNESS_VAR = re.compile(r"\bVCSFT_")
_SENSITIVE = re.compile(r"(~/|\$\{?HOME\b|/home/|/root/|\.ssh/|\.netrc\b|\.config/|\.env\b|\bOPENAI_API_KEY\b|"
                        r"\b[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD)\b|\bsk-[A-Za-z0-9_-]{8,})")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def strip_heredocs(command: str) -> str:
    """The shell text of a command without here-document bodies (the delimiter lines are dropped too)."""
    lines, out, i = command.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for m in _HEREDOC.finditer(line):
            while i < len(lines) and lines[i].strip() != m.group(2):
                i += 1
            i += 1  # the closing delimiter
    return "\n".join(out)


# Python code (also inside here-documents) that writes to an absolute path.
_PY_ABS_WRITE = [
    re.compile(r"""\bopen\(\s*[rbuf]*(['"])(/[^'"]*)\1\s*,\s*[rbuf]*(['"])[^'"]*[wax+][^'"]*\3"""),
    re.compile(r"""\bPath\(\s*(['"])(/[^'"]*)\1\s*\)\s*\.\s*(?:write_text|write_bytes|mkdir|touch|unlink|rename|replace)\b"""),
    re.compile(r"""\bos\.(?:makedirs|mkdir|rename|replace|remove|unlink|rmdir)\(\s*(['"])(/[^'"]*)\1"""),
    re.compile(r"""\bfilepath\s*=\s*[rbuf]*(['"])(/[^'"]*)\1"""),
]
_PARENT_DIR = re.compile(r"(?<![\w.])\.\./")
_SEPARATORS = set("();<>|&")


def in_dir(path: str, directory: str) -> bool:
    """True if `path` is `directory` itself or lies below it ('/w-other' is not inside '/w')."""
    d = directory.rstrip("/")
    return bool(d) and (path == d or path.startswith(d + "/"))


def _mask_workdir(text: str, workdir: str) -> str:
    """Replace the task directory by '.' in `text`, but not a longer sibling name such as '<workdir>-other'."""
    if not workdir:
        return text
    return re.sub(re.escape(workdir.rstrip("/")) + r"(?![A-Za-z0-9_.-])", ".", text)


def _is_separator(token: str | None) -> bool:
    return bool(token) and all(c in _SEPARATORS for c in token)


def _shell_path_violation(shell: str, workdir: str) -> str:
    """Rules on shell words: `..` path components and `cd` to somewhere outside the task directory."""
    text = shell.replace("\\\n", " ").replace("\n", " ; ")
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:  # unbalanced quotes etc.: the regex rules still apply
        return ""
    for i, tok in enumerate(tokens):
        if tok == ".." or tok.startswith("../") or "/../" in tok or tok.endswith("/.."):
            return "it reaches outside the task directory with '..'"
        if tok in ("cd", "pushd") and (i == 0 or _is_separator(tokens[i - 1])):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            target = "" if _is_separator(nxt) else nxt
            if not target or target.startswith(("~", "$", "-")):
                return f"`{tok}` without a path inside the task directory leaves it"
            if target.startswith("/") and not target.startswith("/dev/") and not in_dir(target, workdir):
                return f"it changes into a directory outside the task directory ({target})"
    return ""


def harness_violation(command: str, harness_markers: list[str], workdir: str = "") -> str:
    """Reason why a command crosses the harness boundary, or "" if it is fine."""
    for marker in harness_markers:
        if marker and marker in command:
            return f"it references the harness installation ({marker})"
    if _HARNESS_VAR.search(command):
        return "it reads the harness environment variables"
    m = _SENSITIVE.search(_mask_workdir(command, workdir))  # the task directory itself is fine
    if m:
        return f"it references files or variables outside the task directory ({m.group(1)})"
    if _PARENT_DIR.search(command):
        return "it reaches outside the task directory with '../'"
    for pattern in _PY_ABS_WRITE:  # whole text: covers `python3 -c` and here-documents
        for m in pattern.finditer(command):
            path = m.group(2)
            if not (path.startswith("/dev/") or in_dir(path, workdir)):
                return f"it writes outside the task directory ({path})"
    shell = strip_heredocs(command)
    try:
        argv=shlex.split(shell)
    except ValueError:
        argv=[]
    edit_main=len(argv)==4 and argv[:2]==['sed','-i'] and argv[-1]=='main.py'
    for line in shell.splitlines():
        if not edit_main and _INSPECT.search(line):
            return f"it inspects how {', '.join(TOOLS)} are implemented"
    if _ENV_CMD.search(shell):
        return "it reads the environment variables"
    for pattern in (_ABS_WRITE, _ABS_TARGET):
        for m in pattern.finditer(shell):
            if not in_dir(m.group(1), workdir):
                return f"it writes outside the task directory ({m.group(1)})"
    return _shell_path_violation(shell, workdir)


BLOCKED = "BLOCKED: {reason}. Use a single documented command on main.py only."
REPEAT_WARNING = ("\n\nWARNING: {n} consecutive near-identical commands produced the same result. Repeating "
                  "it will not help: read the output, then change the script or your approach. The task ends after "
                  "{stop} repetitions.")


class GuardedAgentConfig(AgentConfig):
    reconstruction_image: str = ''
    finish_turns: int = 10
    reserve_turns: int = 4
    repeat_warn: int = 3
    """Append a warning from the n-th consecutive near-identical command with an identical result."""
    repeat_stop: int = 6
    """Stop the run (exit status RepeatedActions) at the n-th consecutive repetition (0 = never)."""
    repeat_similarity: float = 0.9
    """Commands at least this similar (difflib ratio) count as the same."""
    harness_markers: list[str] = []
    """Strings (paths) whose appearance in a command means it touches the harness; filled in by video_coder_harness.generate."""
    workdir: str = ""
    """The task directory; absolute paths inside it may be written."""


def _normalize_output(text: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?", "#", text or "")


class GuardedAgent(DefaultAgent):
    def __init__(self, *args, config_class: type = GuardedAgentConfig, **kwargs):
        super().__init__(*args, config_class=config_class, **kwargs)
        self.n_blocked = 0
        self.preview_hash=None
        self.artifacts=versions()
        self.preview_library=None
        state_for(self.config.model_dump(),0,False)
        self.previews=[]
        self.max_repeats = 0
        self._last: tuple[str, str] | None = None
        self._repeats = 0
        if self.config.reconstruction_image:
            self.recent = deque(maxlen=5)
            self.help_docs = {}
            self.latest_preview = None
            self.model.context_builder = self.reconstruction_context

    def reconstruction_context(self, messages):
        from .models import image_data_url
        workspace = Path(self.config.workdir)
        script = workspace / 'main.py'
        code = '(not written yet)'
        if script.is_file():
            code = '\n'.join(f'{number:5} {line}' for number, line in enumerate(script.read_text().splitlines(), 1))
        sections = list(self.help_docs.values())
        sections.append('Current main.py (line numbers are not source):\n' + code)
        sections.append('Recent turns, oldest first:\n' + '\n'.join(self.recent))
        parts = [dict(type='input_text', text='\n\n'.join(sections))]
        if self.latest_preview:
            current = self.latest_preview['script_sha256'] == digest(script)
            label = 'current main.py' if current else 'older code; render again before submitting'
            preview = workspace / self.latest_preview['directory'] / 'frame-001.jpg'
            parts.extend([dict(type='input_text', text=f'Latest successful preview ({label})'),
                          dict(type='input_image', image_url=image_data_url(preview), detail='auto')])
        budget = state_for(self.config.model_dump(), self.n_calls - 1, self.can_submit())
        budget['focus'] = reconstruction_focus(budget)
        parts.append(dict(type='input_text', text='Current turn_budget (overrides initial budget): ' + json.dumps(budget)))
        return [*messages[:2], dict(role='user', content=parts)]

    def remember_turn(self, actions, outputs):
        from .tool_help import guide
        records = []
        for action, output in zip(actions, outputs):
            command = str(action.get('command', ''))
            result = output['output'].partition('<MSWEA_MULTIMODAL_CONTENT>')[0].rstrip()
            if output['returncode'] == 0:
                if result.startswith('vc.') and shlex.split(command)[:1] == ['vc_help']:
                    for name in shlex.split(command)[1:]:
                        self.help_docs[name] = guide([name])
                    continue
                if result.startswith('Saved main.py'):
                    command = command.split('\n', 1)[0] + ' [body omitted]'
                if output['extra'].get('ok') and output['extra'].get('directory'):
                    self.latest_preview = output['extra']
            if len(result) > 10000:
                result = result[:5000] + '\n... truncated ...\n' + result[-5000:]
            records.append(f"{command}\nreturncode={output['returncode']}: {result}")
        if records:
            self.recent.append(f'Turn {self.n_calls}: ' + '\n'.join(records))

    def can_submit(self):
        if not self.preview_hash or self.preview_library!=self.artifacts['vc_tools_sha256']:
            return False
        return (digest(Path(self.config.workdir)/'main.py')==self.preview_hash
                and library_digest()==self.preview_library)

    def next_budget(self):
        return state_for(self.config.model_dump(), self.n_calls, self.can_submit())

    def add_messages(self,*args):
        msgs=[]
        for msg in args:
            if msg.get('role')=='user' and msg.get('extra',{}).get('interrupt_type')=='FormatError':
                if self.config.reconstruction_image:
                    self.recent.append(f"Turn {self.n_calls}: FormatError: " + msg['content'][-1]['text'])
                parts=[dict(p) for p in msg['content']]
                parts[-1]['text']+=correction(self.next_budget())
                msg={**msg,'content':parts}
            msgs.append(msg)
        return super().add_messages(*msgs)

    def run(self, task: str = "", reference_images=None, **kwargs) -> dict:
        """DefaultAgent.run plus optional reference images attached to the first user (task) message.

        `reference_images` accepts paths, data URLs or {"path"|"url"|"data_url": ..., "caption": ...}
        dicts (see video_coder_harness.models.normalize_reference_images). They are passed to the model
        only; the rest of the run (templates, tools, guards) is unchanged.
        """
        setter = getattr(self.model, "set_reference_images", None)
        if setter is not None:
            setter(reference_images or [])
        try:
            return super().run(task=task, **kwargs)
        finally:
            if setter is not None:
                setter([])

    def serialize(self,*args):
        messages=[]
        for original in self.messages:
            m={k:v for k,v in original.items() if k in {'type','role','content','object','output','model','usage','call_id','status'}}
            if m.get('object')=='response':
                m['output']=[p for p in m.get('output',[]) if p.get('type') in ('function_call','message')]
            extra=original.get('extra') or {}
            m['extra']={k:v for k,v in extra.items() if k in {
                'actions','timestamp','exit_status','interrupt_type','blocked','returncode','timeout_stage',
                'seconds','directory','script_sha256','ok','timeout','tool_version','elapsed_ms','before_sha256','after_sha256'}}
            if extra.get('interrupt_type')=='FormatError' and isinstance(extra.get('response'),dict):
                m['extra']['invalid_calls']=[v for v in extra['response'].get('output',[]) if v.get('type')=='function_call']
            if m.get('role')=='exit' and extra.get('exit_status')!='Submitted':
                m['content']=extra.get('exit_status','error')
            messages.append(m)
        info=dict(mini_version=__version__,exit_status=messages[-1]['extra'].get('exit_status') if messages else None,
                  model_stats={'api_calls':self.n_calls})
        return clean(dict(info=info,trajectory_format='mini-swe-agent-1.1',messages=messages,
                     extensions={'previews':self.previews,'tool_versions':{'mini-swe-agent':__version__,'harness':REV,**self.artifacts}}))

    def save(self,path,*args):
        data=self.serialize()
        if path:
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps(data,ensure_ascii=False))
            tmp.replace(path)
        return data

    def _execute(self,action):
        cmd=action.get('command','')
        wd=Path(self.config.workdir)
        p=wd/'main.py'
        t=time.monotonic()
        before=digest(p)
        meta={'before_sha256':before,'tool_version':REV}
        try:
            if not isinstance(cmd,str): raise ValueError('Expected a string command')
            reason=harness_violation(cmd,self.config.harness_markers,self.config.workdir)
            if reason: raise ValueError(reason)
            reference=self.config.reconstruction_image
            submit='echo FIRST_FRAME_COMPLETE' if reference else 'echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
            if cmd.strip()==submit:
                if not self.can_submit(): raise ValueError('Preview the current main.py successfully before submitting.')
                raise Submitted({'role':'exit','content':'','extra':{'exit_status':'Submitted','submission':''}})
            preview = not cmd.lstrip().startswith('cat') and shlex.split(cmd) == [
                'render_first_frame' if reference else 'run_blender', 'main.py']
            if reference and preview and self.can_submit():
                raise ValueError('Unchanged main.py already rendered. Use the existing preview. Fix a visible mismatch or submit if visually satisfactory.')
            if preview:
                self.preview_hash=self.preview_library=None
            rc,out,detail=allowed_command(cmd,wd,json.loads(self.env.config.env['VCSFT_HARNESS']),self.env.config.timeout)
            if reference and 'directory' in detail:
                from .first_frame import feedback
                out=feedback(reference,wd/detail['directory'],out,detail)
            meta.update(detail)
            if preview or 'directory' in detail:
                self.preview_hash=before if rc==0 and detail.get('ok') and detail.get('script_sha256')==before else None
                self.preview_library=detail.get('vc_tools_sha256') if self.preview_hash else None
                self.previews.append(dict(call_id=action.get('tool_call_id'),**detail))
        except ValueError as exc:
            self.n_blocked+=1
            rc,out=1,'BLOCKED: '+str(exc)
            meta['blocked']=str(exc)
        except subprocess.TimeoutExpired:
            rc,out=-1,'Shell command timeout'
            meta.update(timeout_stage='shell',timeout=self.env.config.timeout)
        except OSError as exc:
            rc,out=1,'Command failed: '+str(exc)
        meta.update(elapsed_ms=round(1000*(time.monotonic()-t)),after_sha256=digest(p))
        return dict(output=out,returncode=rc,exception_info='',extra=meta)

    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        if len(actions)!=1:
            self.n_blocked+=len(actions)
            unchanged=digest(Path(self.config.workdir)/'main.py')
            outputs=[dict(output='BLOCKED: one bash call per turn',returncode=1,exception_info='',
                          extra={'blocked':'multiple actions','tool_version':REV,
                                 'before_sha256':unchanged,'after_sha256':unchanged}) for a in actions]
        else:
            outputs = [self._execute(a) for a in actions]  # env.execute raises Submitted on the submit command
        stop = False
        for action, output in zip(actions, outputs):
            text = output.get('output', '')
            if self.config.reconstruction_image:
                text = text.partition('<MSWEA_MULTIMODAL_CONTENT>')[0]
            key = (str(action.get("command", "")), _normalize_output(text))
            same = (self._last is not None and key[1] == self._last[1]
                    and difflib.SequenceMatcher(None, key[0][:3000], self._last[0][:3000]).ratio() >= self.config.repeat_similarity)
            self._repeats = self._repeats + 1 if same else 1
            self._last = key
            self.max_repeats = max(self.max_repeats, self._repeats)
            if self._repeats >= self.config.repeat_warn:
                warning = REPEAT_WARNING.format(n=self._repeats, stop=self.config.repeat_stop or 'never')
                output['output'] = warning.strip() + '\n' + output['output'] if self.config.reconstruction_image else text + warning
            if self.config.repeat_stop and self._repeats >= self.config.repeat_stop:
                stop = True
        if self.config.reconstruction_image:
            self.remember_turn(actions, outputs)
        tv = self.get_template_vars(turn_budget=self.next_budget())
        if getattr(self.model, 'efforts', None):
            if not outputs or any(output['returncode'] for output in outputs):
                self.model.stage = 'repair'
            elif self.config.step_limit and self.config.step_limit - self.n_calls <= self.config.reserve_turns:
                self.model.stage = 'finish'
            elif actions[0]['command'].split() in (['run_blender','main.py'],['render_first_frame','main.py']):
                self.model.stage = 'preview'
            else:
                self.model.stage = 'code'
        added = self.add_messages(*self.model.format_observation_messages(message, outputs, tv))
        if stop:
            raise LimitsExceeded({"role": "exit", "content": "RepeatedActions",
                                  "extra": {"exit_status": "RepeatedActions", "submission": ""}})
        return added
