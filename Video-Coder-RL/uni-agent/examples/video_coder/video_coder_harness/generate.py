"""Run the teacher model in mini-swe-agent over a task file and store one trajectory per task.

Layout of an output directory:
    manifest.json                 config/tasks hashes; a directory is bound to one config
    tasks/<task_id>/workspace/    the agent's cwd (main.py ends up here)
    tasks/<task_id>/traj.json     full mini-swe-agent trajectory (saved after every step)
    tasks/<task_id>/enhancement.json   visible candidate and selected prompt
    tasks/<task_id>/result.json   status, static check, call counts
    summary.json
"""

import os

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

import argparse
import fcntl
import hashlib
import json
import logging
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import yaml
from video_coder_harness.artifact_versions import versions
from video_coder_harness.tool_help import guide
from video_coder_harness.turn_budget import first_turn, state_for, correction
from video_coder_harness import prompt_enhance as enhancement
from jinja2 import StrictUndefined, Template

from minisweagent import __version__ as mini_version
from minisweagent.environments import get_environment
from minisweagent.models import get_model

from video_coder_harness.agent import GuardedAgent, clean
from video_coder_harness.tasks import input_hash
from video_coder_harness.blender_exec import execute
from video_coder_harness.judge import judge_video
from video_coder_harness.static_check import check_file
from video_coder_harness.tasks import Task, file_sha256, is_safe_task_id, load_tasks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# PROJECT_ROOT is the inner video_coder package directory.
REPO_ROOT = PROJECT_ROOT.parents[3]
BIN_DIR = PROJECT_ROOT / "bin"
FINAL_STATUSES = {"accepted", "rejected"}
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)
# Errors after which every further call would fail the same way.
FATAL_ERRORS = {"AuthenticationError", "NotFoundError", "PermissionDeniedError", "BudgetExhausted"}

logger = logging.getLogger("video_coder_harness")


class BudgetExhausted(RuntimeError):
    pass


class CallBudget:
    """Shared across worker threads; checked *before* each API call so no paid response is discarded."""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self.limit and self.used >= self.limit:
                raise BudgetExhausted(f"call budget of {self.limit} exhausted")
            self.used += 1


class BudgetedModel:
    """Charges every API request against the shared budget, including mini-swe-agent's internal retries.

    LitellmModel.query retries `_query` (up to MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT times) on transient errors;
    wrapping `_query` counts each of those HTTP requests. BudgetExhausted is added to the model's abort list so the
    retry loop stops at once instead of backing off and retrying a refused request.
    """

    _log_lock = threading.Lock()

    def __init__(self, model, budget: CallBudget, efforts=None, *, task_dir=None, phase='animation'):
        self.log_path = task_dir / 'model_calls.jsonl' if task_dir else None
        self.phase = phase
        self.turn = 0
        self.context_builder = None
        self.efforts = efforts or {}
        self.stage = 'plan'
        self._model = model
        self._budget = budget
        self.requests = 0
        inner = getattr(model, "_query", None)
        self._wraps_inner = callable(inner)
        if self._wraps_inner:
            def counted_query(*args, **kwargs):
                self._charge()
                self.started = time.time()
                try:
                    self.raw_response = inner(*args, **kwargs)
                    return self.raw_response
                except Exception as exc:
                    self._log_call(self.phase, self.turn, self.requests, self.started, None, exc)
                    raise

            model._query = counted_query
            if isinstance(getattr(model, "abort_exceptions", None), list):
                model.abort_exceptions = [*model.abort_exceptions, BudgetExhausted]

    def _log_call(self, phase, turn, request, started, response, error=None):
        if not self.log_path:
            return
        try:
            raw = response.model_dump(mode='json') if hasattr(response, 'model_dump') else response
            if isinstance(raw, dict) and isinstance(raw.get('output'), list):
                raw = {**raw, 'output': [item for item in raw['output'] if item.get('type') != 'reasoning']}
            record = dict(phase=phase, turn=turn, request=request, timestamp=started,
                          seconds=round(time.time()-started, 3), response=raw,
                          status=type(error).__name__ if error else 'ok')
            if error:
                record['error'] = str(error)[:1500]
                if getattr(error, 'messages', None):
                    record['error'] = error.messages[0].get('content', record['error'])
            line = json.dumps(clean(record), ensure_ascii=False, default=str)
            line = re.sub(r'(?i)data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+', '[redacted]', line)
            with self._log_lock, self.log_path.open('a', encoding='utf-8') as stream:
                stream.write(line + '\n')
        except Exception as exc:
            logging.warning('Failed to log model response: %s', type(exc).__name__)

    def _request(self, stage, method, messages, **kwargs):
        if stage not in self.efforts:
            return method(messages, **kwargs)
        config = self._model.config
        original = config.model_kwargs
        options = dict(original)
        options.pop('reasoning_effort', None)
        options['reasoning'] = dict(options.get('reasoning') or {}, effort=self.efforts[stage])
        config.model_kwargs = options
        try:
            logging.info('Qwen stage=%s effort=%s', stage, self.efforts[stage])
            return method(messages, **kwargs)
        finally:
            config.model_kwargs = original

    def description_request(self, messages, stats):
        self._budget.take()
        stats['n_requests']+=1
        started = time.time()
        try:
            response = self._request('enhance', self._model.describe, messages)
        except Exception as exc:
            self._log_call('enhance', 1, stats['n_requests'], started, None, exc)
            raise
        self._log_call('enhance', 1, stats['n_requests'], started, response)
        return response

    @staticmethod
    def recoverable(exc):
        import litellm
        return isinstance(exc, (TimeoutError, ConnectionError, litellm.Timeout, litellm.RateLimitError,
                                litellm.APIConnectionError, litellm.InternalServerError, litellm.ServiceUnavailableError))

    def _charge(self) -> None:
        self._budget.take()
        self.requests += 1

    def query(self, messages, **kwargs):
        self.last_turn_start=self.requests
        if not self._wraps_inner:  # models without an HTTP layer (deterministic test models)
            self._charge()
        stage = self.stage
        if self.efforts and messages and messages[-1].get('extra', {}).get('interrupt_type') == 'FormatError':
            stage = 'repair'
        if self.context_builder:
            messages = self.context_builder(messages)
        self.turn += 1
        self.started = time.time()
        self.raw_response = None
        try:
            result = self._request(stage, self._model.query, messages, **kwargs)
        except Exception as exc:
            if self.raw_response is not None or not self._wraps_inner:
                self._log_call(self.phase, self.turn, self.requests, self.started, self.raw_response, exc)
            raise
        self._log_call(self.phase, self.turn, self.requests, self.started,
                       self.raw_response if self._wraps_inner else result)
        return result

    def __getattr__(self, name):
        return getattr(self._model, name)


def load_config(path: str | Path, overlays: list[str | Path] = ()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for overlay in overlays:
        cfg = deep_merge(cfg, yaml.safe_load(Path(overlay).read_text()))
    cfg["harness"] = _expand_env(cfg["harness"])
    if "bpy_python" in cfg["harness"]:
        bpy = REPO_ROOT / cfg["harness"]["bpy_python"]
        if bpy.resolve(strict=True) != REPO_ROOT / "envs/bpy-python":
            raise ValueError("Unexpected bpy interpreter")
        cfg["harness"]["bpy_python"] = str(bpy.resolve())
    if cfg["harness"]["judge"]["enabled"]: raise ValueError("White model judge disabled")
    cfg["model"] = _expand_env(cfg["model"])  # e.g. api_base: ${VLLM_API_BASE}; prompts are left untouched
    if cfg.get("harness", {}).get("judge"):
        cfg["harness"]["judge"] = _expand_env(cfg["harness"]["judge"])
    enhancement.validate_config(cfg)
    cfg['artifacts']=versions()
    cfg['harness']['vc_tools_sha256']=cfg['artifacts']['vc_tools_sha256']
    first_turn(cfg['agent'])
    return cfg


def _expand_env(value):
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, str) and "${" in value:
        expanded = os.path.expandvars(value)
        if "${" in expanded:
            sys.exit(f"unset environment variable in config value: {value}")
        return expanded
    return value


# litellm provider prefix -> environment variable that holds the API key (read by litellm itself, never by us)
API_KEY_ENV = {"openai/": "OPENAI_API_KEY", "moonshot/": "MOONSHOT_API_KEY"}


def missing_api_key(model_name: str) -> str:
    """Name of the unset API-key variable for this model, or "" (unknown providers and local servers are not checked)."""
    for prefix, var in API_KEY_ENV.items():
        if model_name.startswith(prefix) and not os.environ.get(var):
            return var
    return ""


def deep_merge(base: dict, override: dict) -> dict:
    """Nested dicts merge key by key; any other value in `override` replaces the base value."""
    out = dict(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def harness_markers(harness: dict) -> list[str]:
    """Paths of the harness itself; a command mentioning one is blocked (see video_coder_harness.agent)."""
    bpy_env_dir = str(Path(os.path.expandvars(harness["bpy_python"])).parent.parent)
    return [str(PROJECT_ROOT / "video_coder_harness"), str(PROJECT_ROOT / "bin"), str(PROJECT_ROOT / "configs"),
            bpy_env_dir, str(Path(harness["bpy_python"]).parent / "blender-libs")]


def agent_env_vars(cfg_env: dict, harness: dict) -> dict:
    """Env for agent subshells: our bin/ on PATH, and credentials blanked so they cannot leak into trajectories."""
    env = {k: "" for k in os.environ if _SECRET_ENV.search(k)}
    env |= dict(cfg_env)
    env["PATH"] = f"{BIN_DIR}:{os.environ.get('PATH', '')}"
    env["VCSFT_PYTHON"] = sys.executable
    env["VCSFT_HARNESS"] = json.dumps(harness)  # read by bin/run_blender
    return env


def template_vars(cfg: dict) -> dict:
    h = cfg["harness"]
    tools = guide(reconstruction=h.get('reconstruction', False))
    return {
        "blender_version": h["blender_version"] or "<unset>",
        "blender_available": h["blender_available"],
        "fps": h["fps"],
        "frame_count": h["frame_count"],
        "max_frame_count": h.get("max_frame_count", h["frame_count"]),
        "resolution": h["resolution"],
        "script_name": h["script_name"],
        "output_video": h["output_video"],
        "visual_feedback": bool(h.get("visual_feedback")),
        "vc_tools_documentation": tools,
        "initial_turn_budget": first_turn(cfg['agent']),
        "reconstruction": bool(h.get('reconstruction')),
        "finish_turns": cfg['agent']['finish_turns'],
        "reserve_turns": cfg['agent']['reserve_turns'],
        "interaction_limit": cfg["agent"]["step_limit"],
        "preview_frames": h.get("preview_frames", 8),
        "judge_enabled": bool((h.get("judge") or {}).get("enabled")),
    }


def render_prompts(cfg: dict, task: Task, effective=None) -> dict:
    tv = template_vars(cfg) | {"task": enhancement.original(task.prompt) if effective is None else effective}
    return {
        name: Template(cfg["agent"][name], undefined=StrictUndefined).render(**tv)
        for name in ("system_template", "instance_template")
    }


def is_model_turn(m: dict) -> bool:
    """Chat Completions assistant message or Responses API response object."""
    return m.get("role") == "assistant" or m.get("object") == "response"


def count_format_errors(messages: list[dict]) -> int:
    return sum(m.get("extra", {}).get("interrupt_type") == "FormatError" for m in messages)


def task_dir_for(run_dir: Path, task_id: str) -> Path:
    """<run>/tasks/<task_id>, refusing ids that would point anywhere else (e.g. `..`)."""
    tasks_root = (run_dir / "tasks").resolve()
    task_dir = run_dir / "tasks" / task_id
    if not is_safe_task_id(task_id) or task_dir.resolve().parent != tasks_root:
        raise ValueError(f"unsafe task id {task_id!r}: its directory would be outside {tasks_root}")
    return task_dir


def fingerprint(cfg):
    root=REPO_ROOT
    files=[*sorted(Path(__file__).parent.rglob('*.py')),*(PROJECT_ROOT/'bin').glob('*'),
           *(PROJECT_ROOT/'configs').glob('*.yaml'), *(PROJECT_ROOT/'configs').glob('*.md'),*(root/'envs').glob('*.txt'),
           root/'envs/bpy-python',root/'run_our_bmk.py',root/'run_our_bmk.sh']
    return config_hash(dict(artifacts=versions(),files={str(p):file_sha256(p) for p in files if p.is_file()},
                            config=clean(cfg),python=sys.version,prefix=sys.prefix,mini=mini_version))


class EnhancementRecordError(ValueError):
    """The selected prompt could not be recorded or verified."""


def _safe_prompt(text):
    text = clean(text)
    text = re.sub(r"(?i)data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+", "[redacted]", text)
    return re.sub(r"(?im)\bauthorization\s*:[^\n]*", "[redacted]", text)


def save_enhancement(task_dir, task, stats, candidate):
    generated = _safe_prompt(candidate.text) if candidate.text else None
    original = _safe_prompt(task.prompt)
    selected = generated if stats["status"] == "success" else original
    effective = enhancement.original(selected)
    snapshot = dict(
        schema_version=enhancement.SNAPSHOT_VERSION, task_id=task.id, model_name=stats["model_name"],
        status=stats["status"], response_status=candidate.response_status, text_source=candidate.source,
        output_types=list(candidate.output_types), original_prompt=original, generated_prompt=generated,
        effective_prompt=effective, failure_reason=stats["failure_reason"],
        word_count=len(generated.split()) if generated else None,
        character_count=len(generated) if generated else None,
    )
    payload = json.dumps(clean(snapshot), ensure_ascii=False, indent=2).encode("utf-8")
    path = task_dir / "enhancement.json"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=task_dir, suffix=".part", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
        tmp_path.replace(path)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise EnhancementRecordError("Cannot write enhancement.json") from exc
    stats.update(snapshot_version=enhancement.SNAPSHOT_VERSION, snapshot_sha256=hashlib.sha256(payload).hexdigest())
    return effective


def verify_enhancement(task_dir, task, stats, enabled, effective):
    path = task_dir / "enhancement.json"
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise EnhancementRecordError("Cannot read enhancement.json") from exc
    if (stats.get("snapshot_version") != enhancement.SNAPSHOT_VERSION
            or hashlib.sha256(payload).hexdigest() != stats.get("snapshot_sha256")):
        raise EnhancementRecordError("Enhancement snapshot digest mismatch")
    try:
        record = json.loads(payload)
    except ValueError as exc:
        raise EnhancementRecordError("Malformed enhancement.json") from exc
    if (not isinstance(record, dict) or record.get("schema_version") != enhancement.SNAPSHOT_VERSION or record.get("task_id") != task.id
            or record.get("original_prompt") != _safe_prompt(task.prompt)
            or any(k not in record or record[k] != stats.get(k) for k in ("status", "model_name", "failure_reason"))):
        raise EnhancementRecordError("Enhancement metadata mismatch")
    generated = record.get("generated_prompt")
    status = stats["status"]
    if status == "success":
        if (not enabled or stats["failure_reason"] or record.get("response_status") != "completed"
                or not isinstance(generated, str) or not generated.strip()):
            raise EnhancementRecordError("Invalid enhancement selection")
        expected = enhancement.original(generated)
    else:
        if (status != ("fallback" if enabled else "disabled")
                or bool(stats["failure_reason"]) != enabled or (not enabled and generated is not None)):
            raise EnhancementRecordError("Invalid original prompt selection")
        expected = enhancement.original(_safe_prompt(task.prompt))
    if effective != expected or record.get("effective_prompt") != expected:
        raise EnhancementRecordError("EffectivePromptMismatch")


def audit(task,cfg,task_dir,traj,stats=None):
    from video_coder_harness.models import image_data_url, DEFAULT_REFERENCE_CAPTION
    from video_coder_harness.execution_policy import digest
    workspace=task_dir/'workspace'
    messages=traj['messages']
    user=messages[1]
    def require(condition,reason):
        if not condition: raise ValueError(reason)
    if stats is None:
        stats=json.loads((task_dir/'result.json').read_text())['enhancement']
    current=versions()
    require(current==cfg['artifacts'] and all(
        traj['extensions']['tool_versions'].get(k)==v for k,v in current.items()),'Artifact version mismatch')
    require(stats['model_name']==cfg['model']['model_name'],'Enhancement model changed')
    source=json.loads((task_dir/'task.json').read_text())
    require(source==dict(id=task.id,prompt=task.prompt,images=task.images,meta=task.meta),'Original task mismatch')
    require(user['role']=='user' and len(user['content'])==3,'Input shape mismatch')
    text=user['content'][0]['text']
    marker='__VC_EFFECTIVE_DESCRIPTION_SLOT__'
    left,right=render_prompts(cfg,task,marker)['instance_template'].split(marker)
    require(text.startswith(left) and text.endswith(right) and len(text)>len(left)+len(right),'Template mismatch')
    effective=text[len(left):len(text)-len(right)]
    verify_enhancement(task_dir, task, stats, cfg['enhancement']['enabled'], effective)
    prompts=render_prompts(cfg,task,effective)
    binding={}
    enhancement.bind(binding,effective,prompts)
    require(all(stats.get(k)==v for k,v in binding.items()),'Description digest mismatch')
    require(messages[0]['role']=='system' and messages[0]['content']==prompts['system_template']
            and user['content']==[
                dict(type='input_text',text=prompts['instance_template']),
                dict(type='input_text',text='image 1: '+DEFAULT_REFERENCE_CAPTION),
                dict(type='input_image',image_url=image_data_url(task.images[0]),detail='auto')],'Input mismatch')
    used=0
    can_submit=False
    previews={p['call_id']:p for p in traj['extensions']['previews']}
    calls={}
    pending=[]
    multiple=False
    last=None
    for m in messages[2:]:
        if m.get('object')=='response':
            used+=1
            count=sum(item.get('type')=='function_call' for item in m['output'])
            require(count and not pending,'Missing or outstanding action')
            multiple=count>1
            for item in m['output']:
                if item['type']!='function_call': continue
                cid=item['call_id']
                require(cid and item['name']=='bash' and cid not in calls,'Duplicate call')
                calls[cid]=json.loads(item['arguments'])['command'].strip()
                pending.append(cid)
        elif m.get('type')=='function_call_output':
            cid=m['call_id']
            require(cid and pending and cid==pending.pop(0),'Unpaired result')
            if multiple:
                require(m['extra'].get('blocked')=='multiple actions' and m['extra']['returncode']==1
                        and m['extra']['before_sha256']==m['extra']['after_sha256'] and cid not in previews,
                        'Multiple actions must be rejected together')
            imgs=[part['image_url'] for part in m['output'] if isinstance(part,dict) and part.get('type')=='input_image']
            p=previews.get(cid)
            expected=[]
            if not multiple and calls[cid].split()==['run_blender','main.py']:
                last=None
            if p and 'directory' in p:
                require(re.fullmatch(r'previews/[a-f0-9]{12}',p['directory']),'Invalid preview location')
                d=workspace/p['directory']
                r=json.loads((d/'report.json').read_text())
                require(r['script_sha256']==p['script_sha256'] and r['ok']==p['ok'],'Preview report mismatch')
                if 'frame_stats' in r:
                    expected=[image_data_url(d/f'frame-{i:03}.jpg') for i in r['preview_frames']]
                if p['ok']:
                    require(calls[cid].split()==['run_blender','main.py'] and
                            r['vc_tools_sha256']==p['vc_tools_sha256']==current['vc_tools_sha256'],
                            'Preview library mismatch')
                    require(len(expected)==cfg['harness']['preview_frames'] and m['extra']['returncode']==0,'Missing preview')
                    last=r
            require(imgs==expected,'Unexpected or changed tool image')
            can_submit=bool(last and last['script_sha256']==m['extra'].get('after_sha256'))
            visible=m['output']
            if isinstance(visible,list):
                visible=visible[0]['text']
            require(json.loads(visible).get('turn_budget')==state_for(cfg['agent'],used,can_submit),
                    'Observation budget mismatch')
        elif m.get('role')=='user':
            require(m.get('extra',{}).get('interrupt_type')=='FormatError' and all(v.get('type')=='input_text' for v in m['content']),'Extra input')
            used+=1
            require(not pending and m['content'][-1]['text'].endswith(correction(state_for(cfg['agent'],used,can_submit))),
                    'Correction budget mismatch')
        else:
            require(m is messages[-1] and m.get('role')=='exit','Unexpected trajectory item')
    require(can_submit and used==traj['info']['model_stats']['api_calls'] and
            (not cfg['agent']['step_limit'] or used<=cfg['agent']['step_limit']),'Invalid turn count or preview')
    require(not multiple and len(pending)==1 and calls[pending[0]]=='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
            and messages[-1].get('extra',{}).get('exit_status')=='Submitted','Submission missing')
    require(last and last['script_sha256']==digest(workspace/'main.py'),'Last preview does not match')
    return dict(complete=True,artifacts=current,inputs=input_hash(task),prompt_digests=binding,
                enhancement_sha256=stats['snapshot_sha256'],
                turns=used,actions=len(calls),results=len(calls)-1,submission=pending[0],
                script_sha256=last['script_sha256'],preview_settings=last['settings'])

def reconstruct(task, cfg, task_dir, budget, summary):
    workspace = task_dir / 'workspace'
    path = task_dir / 'reconstruction_traj.json'
    harness = dict(cfg['harness'], reconstruction=True, preview_frames=1)
    options = cfg['agent'] | cfg['reconstruction']
    stage = dict(cfg, agent=options, harness=harness)
    model_cfg = deepcopy(cfg['model'])
    model_cfg['format_error_template'] = model_cfg['format_error_template'].replace(
        'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT', 'FIRST_FRAME_COMPLETE')
    model = BudgetedModel(get_model(config=model_cfg), budget, cfg.get('stage_efforts'),
                          task_dir=task_dir, phase='reconstruction')
    environment = dict(cfg['environment'], cwd=str(workspace))
    environment['env'] = agent_env_vars(environment.get('env', {}), harness)
    agent = GuardedAgent(model, get_environment(environment, default_type='local'), **options,
                         reconstruction_image=task.images[0], harness_markers=harness_markers(harness),
                         workdir=str(workspace.resolve()), output_path=path)
    started = time.monotonic()
    try:
        info = agent.run(task=task.prompt, reference_images=task.images, **template_vars(stage))
        summary['exit_status'] = info.get('exit_status')
        if summary['exit_status'] != 'Submitted' or not agent.can_submit():
            return False
        snapshot = task_dir / 'reconstructed_main.py'
        shutil.copyfile(workspace / 'main.py', snapshot)
        summary['script_sha256'] = file_sha256(snapshot)
        return summary['script_sha256'] == agent.preview_hash
    except Exception as exc:
        summary['exit_status'] = type(exc).__name__
        raise
    finally:
        summary.update(n_calls=agent.n_calls, n_requests=model.requests,
                       seconds=round(time.monotonic()-started, 3), preview_count=len(agent.previews),
                       mse_history=[item['mse'] for item in agent.previews if 'mse' in item],
                       comparisons=[f"workspace/{item['directory']}/comparison.png"
                                    for item in agent.previews if 'mse' in item])
        agent.save(path)
        (task_dir / 'reconstruction.json').write_text(json.dumps(summary, indent=2))


def run_task(task: Task, cfg: dict, run_dir: Path, budget: CallBudget, *, progress=None) -> dict:
    task_dir = task_dir_for(run_dir, task.id)
    workspace = task_dir / "workspace"
    task_dir.mkdir(parents=True,exist_ok=False)
    workspace.mkdir()
    inputs=input_hash(task)
    traj_path=task_dir/'traj.json'
    prev=None
    attempt=1
    (task_dir / "task.json").write_text(json.dumps(
        {"id": task.id, "prompt": task.prompt, "images": task.images, "meta": task.meta}, ensure_ascii=False, indent=2))

    env_cfg = dict(cfg["environment"])
    env_cfg["cwd"] = str(workspace)
    env_cfg["env"] = agent_env_vars(env_cfg.get("env", {}), cfg["harness"])
    env = get_environment(env_cfg, default_type="local")
    model = BudgetedModel(get_model(config=deepcopy(cfg["model"])), budget, cfg.get('stage_efforts'), task_dir=task_dir)
    reconstruction = {'n_requests': 0}
    stats=enhancement.stats(cfg['model']['model_name'])
    started = time.monotonic()
    if progress is not None:
        progress.update(model=model, stats=stats, started=started, reconstruction=reconstruction)
    agent_start = agent = None
    error = None
    try:
        if versions()!=cfg['artifacts']:
            raise ValueError('Artifacts changed before generation')
        with ThreadPoolExecutor(max_workers=1) as pool:
            scene = pool.submit(reconstruct, task, cfg, task_dir, budget, reconstruction)
            candidate = enhancement.enhance(cfg, task, model, stats)
            effective = save_enhancement(task_dir, task, stats, candidate)
            enhancement.bind(stats,effective,render_prompts(cfg,task,effective))
            if not scene.result():
                raise ValueError('First frame was not successfully previewed and submitted')
        if input_hash(task)!=inputs or file_sha256(workspace/'main.py')!=reconstruction['script_sha256']:
            raise ValueError('Input or reconstruction changed before animation')
        agent_start=time.monotonic()
        agent = GuardedAgent(model, env, **cfg["agent"], harness_markers=harness_markers(cfg["harness"]),
                             workdir=str(workspace.resolve()), output_path=traj_path)
        if progress is not None:
            progress.update(agent=agent)
        info = agent.run(task=effective, reference_images=task.images, **template_vars(cfg))
        exit_status = info.get("exit_status", "")
    except Exception as e:
        exit_status, error = type(e).__name__, type(e).__name__

    refused=exit_status=='BudgetExhausted' and model.requests==getattr(model,'last_turn_start',-1)
    n_calls=max(0,getattr(agent,'n_calls',0)-int(refused))
    messages=getattr(agent,'messages',[])
    script = workspace / cfg["harness"]["script_name"]
    n_format_errors = count_format_errors(messages)
    check = {"ok": False, "errors": [], "warnings": [], "stats": {}}
    agent_seconds=round(time.monotonic()-agent_start,3) if agent_start is not None else 0.0
    validation={'complete':False}
    execution=None
    judgement=None
    try:
        if script.is_file(): check=check_file(script)
        if script.is_file(): shutil.copy(script,task_dir/'final_script.py')
        if error is None and exit_status=='Submitted' and check['ok']:
            if not cfg['harness']['blender_available']: raise ValueError('Rendering disabled')
            validation=audit(task,cfg,task_dir,json.loads(traj_path.read_text()),stats)
            if input_hash(task)!=inputs: raise ValueError('Input changed during generation')
            execution=final_execution(script,task_dir,cfg['harness'])
            if execution['ok'] and (execution.get('vc_tools_sha256')!=cfg['artifacts']['vc_tools_sha256']
                    or versions()!=cfg['artifacts']):
                raise ValueError('Library changed during final render')
            if execution['script_sha256']!=validation['script_sha256']:
                raise ValueError('Final script digest mismatch')
    except Exception as e:
        error,exit_status=f'{type(e).__name__}: {e}','HarnessError'
    if error is not None:
        status='budget_exhausted' if exit_status=='BudgetExhausted' else 'error'
    elif execution and execution['ok'] and validation['complete']:
        status='accepted'
    else:
        status='rejected'
    judge_calls = (judgement or {}).get("n_calls", 0)
    attempts=stats['n_requests']+model.requests+judge_calls+reconstruction['n_requests']
    result = {
        "task_id": task.id,
        "enhancement": stats,
        "reconstruction": reconstruction,
        "requests_this_attempt": attempts,
        "status": status,
        "exit_status": exit_status,
        "error": error,
        "static_check": check,
        "execution": execution,
        "judge": judgement,
        "verification": ("blender_render+judge" if judgement is not None else "blender_render")
                        if cfg["harness"]["blender_available"] else "static_only",
        "attempt": attempt,
        "n_calls": n_calls,
        "n_requests": model.requests,
        "judge_calls": judge_calls,
        "n_calls_total": (prev or {}).get("n_calls_total", 0) + attempts,
        "n_steps": sum(is_model_turn(m) for m in messages),
        "n_format_errors": n_format_errors,
        "n_blocked": getattr(agent,"n_blocked",0),
        "max_repeats": getattr(agent,"max_repeats",0),
        "cost": getattr(agent,"cost",0.0),
        "model_name": cfg["model"]["model_name"],
        "seconds": round(time.monotonic() - started, 1),
    }
    result=clean(result)
    if traj_path.exists():
        traj=json.loads(traj_path.read_text())
        traj['extensions'].update(validation=validation,status=status,render_config=cfg['harness'],
                agent_seconds=agent_seconds,agent_limit=cfg['agent']['wall_time_limit_seconds'],
                final_report='final_run/report.json' if execution else None,final=execution,
                total_seconds=result['seconds'],input_sha256=inputs)
        tmp=traj_path.with_suffix('.part')
        tmp.write_text(json.dumps(clean(traj),ensure_ascii=False))
        tmp.replace(traj_path)
    (task_dir/'result.json').write_text(json.dumps(result,indent=2))
    return result


def crash_result(run_dir: Path, task: Task, exc: Exception, cfg: dict, progress=None) -> dict:
    """Result for a task whose run_task raised (e.g. while preparing its workspace); retried on resume."""
    prev = read_result(run_dir, task.id) or {}
    progress=progress or {}
    stats=progress.get('stats',enhancement.stats(cfg['model']['model_name']))
    attempts=getattr(progress.get('model'),'requests',0)
    total=attempts+stats['n_requests']+progress.get('reconstruction',{}).get('n_requests',0)
    elapsed=time.monotonic()-progress['started'] if 'started' in progress else 0.0
    result = {
        "task_id": task.id, "status": "error", "exit_status": "HarnessError", "error": type(exc).__name__,
        "static_check": {"ok": False, "errors": [], "warnings": [], "stats": {}}, "execution": None, "judge": None,
        "verification": "none", "attempt": prev.get("attempt", 0) + 1, "n_calls": getattr(progress.get('agent'),'n_calls',0), "n_requests": attempts,
        "enhancement":stats,"requests_this_attempt":total,
        "judge_calls": 0, "n_calls_total": prev.get("n_calls_total", 0)+total, "n_steps": 0, "n_format_errors": 0,
        "n_blocked": 0, "max_repeats": 0, "cost": 0.0, "model_name": cfg["model"]["model_name"], "seconds": round(elapsed,1),
    }
    try:
        task_dir = task_dir_for(run_dir, task.id)
    except ValueError:
        return result  # nowhere safe to write it
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def lock_run_dir(run_dir: Path):
    """Exclusive lock on the output directory; a second generate process on the same directory exits.

    Returns the open lock file, which must stay referenced for the lifetime of the process.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / ".lock"
    fd = open(path, "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.seek(0)
        holder = fd.read().strip() or "unknown process"
        fd.close()
        sys.exit(f"{run_dir} is in use by another video_coder_harness.generate process ({holder}); wait for it to finish or "
                 "use a different --output directory")
    fd.seek(0)
    fd.truncate()
    fd.write(f"pid {os.getpid()} on {socket.gethostname()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    fd.flush()
    return fd


def judgement_min_score(cfg: dict) -> int:
    return (cfg["harness"].get("judge") or {}).get("min_score", 0)


def run_judge(task: Task, task_dir: Path, execution: dict, judge_cfg: dict, budget: CallBudget) -> dict:
    """VLM check that the accepted render shows the description; saved to final_run/judge.json."""
    video = execution["video"]
    try:
        judgement = judge_video(task.prompt, task_dir / "final_run" / "output.mp4", video["n_frames"],
                                video.get("fps") or 24, judge_cfg, take_call=budget.take)
    except BudgetExhausted as e:
        judgement = {"verdict": "error", "error": str(e), "exit_status": "BudgetExhausted", "n_calls": 0}
    except Exception as e:  # API failure: the task is retried on resume, not rejected
        judgement = {"verdict": "error", "error": f"{type(e).__name__}: {e}", "exit_status": "JudgeError", "n_calls": 1}
    (task_dir / "final_run" / "judge.json").write_text(json.dumps(judgement, indent=2, ensure_ascii=False))
    return judgement


def final_execution(script: Path, task_dir: Path, harness: dict) -> dict:
    """Re-run the submitted script from scratch in a fresh directory; keep its video next to the result."""
    run_dir = task_dir / "final_run"
    run_dir.mkdir()
    shutil.copy(script, run_dir / harness["script_name"])
    report = execute(run_dir / harness["script_name"], run_dir, harness)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    return {k: report.get(k) for k in ("ok","vc_tools_sha256","problems","error","seconds","video","timeout_stage","timeout","settings","script_sha256","render_seconds","build_seconds","init_seconds")}


def blender_preflight(harness):
    with tempfile.TemporaryDirectory() as td:
        script=Path(td)/"preflight.py"
        script.write_text(PREFLIGHT_SCRIPT)
        r=execute(script,td,harness,"preflight")
        if not r["ok"]: raise RuntimeError(f"preflight failed: {r.get('error')} {r.get('problems')}")
        return r

PREFLIGHT_SCRIPT = 'import bpy\ns=bpy.context.scene\ncube=bpy.data.objects["Cube"]\ncube.data.materials.clear()\nm=bpy.data.materials.new("Vermilion")\nm.use_nodes=True\nm.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(.8,.01,.01,1)\ncube.data.materials.append(m)\nfor i,x in [(1,-1.6),(s.frame_end,1.6)]:\n    cube.location.x=x\n    cube.keyframe_insert(data_path="location",frame=i)\ns.camera=bpy.data.objects["Camera"]\n'

def read_result(run_dir: Path, task_id: str) -> dict | None:
    if not is_safe_task_id(task_id):
        return None
    path = run_dir / "tasks" / task_id / "result.json"
    return json.loads(path.read_text()) if path.is_file() else None


def calls_used(run_dir: Path) -> int:
    return sum(json.loads(p.read_text()).get("n_calls_total", 0) for p in (run_dir / "tasks").glob("*/result.json"))


def write_manifest(run_dir: Path, cfg: dict, tasks_path: Path,tasks,preflight) -> None:
    manifest = {
        "config_sha256": config_hash(cfg),
        "tasks_file": str(tasks_path.resolve()),
        "tasks_sha256": file_sha256(tasks_path),
        "model_name": cfg["model"]["model_name"],
        "mini_swe_agent_version": mini_version,
        "config": clean(cfg),
        "fingerprint":fingerprint(cfg),"inputs":[input_hash(t) for t in tasks],"preflight":preflight,
    }
    path = run_dir / "manifest.json"
    if path.exists(): raise FileExistsError('Use a new attempt directory')
    manifest.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", required=True, help=".jsonl or .json task file")
    p.add_argument("--output", required=True, help="fresh run directory")
    p.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "teacher.yaml"))
    p.add_argument("--overlay", action="append", default=[],
                   help="YAML merged over --config (repeatable), e.g. to swap the model but keep the prompts")
    p.add_argument("--model", help="override model.model_name, e.g. openai/<model-id>")
    p.add_argument("--prompt-field", help="task field holding the scene description (auto-detected by default)")
    p.add_argument("--id-field", default="id")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="number of tasks to take after --offset (0 = all)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-calls", type=int, required=False, default=0,
                   help="total API call budget for this output directory, across resumes (0 = unlimited)")
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--batch-preflight")
    p.add_argument("--dry-run", action="store_true", help="render prompts to plan.json; no API calls")
    args = p.parse_args()
    # Also protect direct invocation of the generation module.
    run_dir = Path(args.output).absolute()
    if run_dir.resolve() != run_dir or REPO_ROOT not in run_dir.parents:
        sys.exit("Output must be inside this project without linked directories")
    if Path(sys.prefix).resolve() != REPO_ROOT / "envs/vcColor":
        sys.exit("Unexpected Python environment")
    for path in (args.config, *args.overlay):
        if not Path(path).resolve().is_relative_to(REPO_ROOT):
            sys.exit("Configuration must be inside this project")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config, args.overlay)
    if args.model:
        cfg["model"]["model_name"] = args.model
    tasks_path = Path(args.tasks)
    tasks = load_tasks(tasks_path, args.prompt_field, args.id_field,benchmark=args.benchmark)
    tasks = tasks[args.offset:]
    if args.limit:
        tasks = tasks[: args.limit]

    if run_dir.exists(): sys.exit('Use a fresh attempt directory')
    if args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
        plan = {"n_tasks": len(tasks), "model_name": cfg["model"]["model_name"], "first_task_id": tasks[0].id if tasks else None,
                "prompts_for_first_task": render_prompts(cfg, tasks[0], '[enhanced task placeholder]') if tasks else None,
                "enhancement_template": enhancement.instructions(cfg)}
        (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
        print(f"dry run: {len(tasks)} tasks; rendered prompts in {run_dir / 'plan.json'}")
        return

    if not cfg["harness"]["blender_version"]:
        sys.exit("set harness.blender_version in the config (the Blender version the scripts must target)")
    if var := missing_api_key(cfg["model"]["model_name"]):
        sys.exit(f"{var} is not set")

    run_lock = lock_run_dir(run_dir)  # noqa: F841  (held until the process exits)
    if args.batch_preflight:
        path=Path(args.batch_preflight).resolve()
        if not args.benchmark or path!=run_dir.resolve().parents[1]/'preflight.json': sys.exit('Invalid batch marker')
        data=json.loads(path.read_text())
        preflight=data['report']
        if data['fingerprint']!=fingerprint(cfg) or not preflight['ok'] or preflight['mode']!='preflight':
            sys.exit('Batch preflight mismatch')
    else:
        preflight=blender_preflight(cfg['harness'])
    write_manifest(run_dir,cfg,tasks_path,tasks,preflight)
    used = calls_used(run_dir)
    if args.max_calls and used >= args.max_calls:
        sys.exit(f"call budget already used: {used}/{args.max_calls}")
    budget = CallBudget(args.max_calls - used if args.max_calls else 0)

    todo = tasks
    logger.info("%d tasks selected, %d to run, %d API calls used so far", len(tasks), len(todo), used)

    stop = threading.Event()

    def worker(t: Task) -> dict | None:
        if stop.is_set():
            return None
        progress={}
        try:
            r = run_task(t, cfg, run_dir, budget,progress=progress)
        except Exception as e:  # keep the other tasks running; this one is retried on resume
            logger.error("task %s crashed: %s", t.id,type(e).__name__)
            r = crash_result(run_dir, t, e, cfg,progress)
        if r["exit_status"] in FATAL_ERRORS:
            stop.set()
            logger.error("stopping: %s: %s", r["exit_status"], r["error"])
        return r

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, t) for t in todo]
        for fut in as_completed(futures):
            r = fut.result()
            if r is None:
                continue
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            logger.info("%s %s (%s, %d calls)", r["task_id"], r["status"], r["exit_status"], r["n_calls"])

    all_status: dict[str, int] = {}
    for t in tasks:
        r = read_result(run_dir, t.id)
        s = r["status"] if r else "pending"
        all_status[s] = all_status.get(s, 0) + 1
    enhancements=[(read_result(run_dir,t.id) or {}).get('enhancement',{}) for t in tasks]
    summary = {"enhancement_requests": sum(x.get('n_requests',0) for x in enhancements),
               "enhancement_fallbacks": sum(x.get('status')=='fallback' for x in enhancements),
               "this_run": counts, "all_selected_tasks": all_status, "api_calls_used_total": calls_used(run_dir)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if not tasks or all_status.get("accepted")!=len(tasks): sys.exit(1)


if __name__ == "__main__":
    main()
