"""Run the same synthetic harness preflight twice. No provider, samples or credentials."""
import json
import os
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'Video-Coder-RL/uni-agent/examples/video_coder'))
from video_coder_harness import generate as g
from video_coder_harness.execution_policy import allowed_command


def snapshot(cache):
    files = [p for p in cache.rglob('*') if p.is_file()]
    return dict(files=len(files), bytes=sum(p.stat().st_size for p in files))


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(exist_ok=False)
    name = os.environ['VC_CUDA_CACHE_ID']
    cache = root / 'envs/runtime/cache' / ('cuda-' + name)
    if cache.exists():
        raise ValueError('Use a fresh cache ID')
    cfg = g.load_config(g.PROJECT_ROOT/'configs/teacher.yaml', [g.PROJECT_ROOT/'configs/gpt_local.yaml'])
    h = cfg['harness']
    assert h['render_device'] == 'GPU' and h['preflight_timeout'] == 600
    good = True
    for index in (1, 2):
        folder = out / f'pass-{index}'
        folder.mkdir()
        rc, stdout, _ = allowed_command("printf 'shell-ok' | sed 's/ok/ready/'", folder, h, 15)
        if rc or stdout != 'shell-ready':
            raise RuntimeError('Shell preflight failed')
        script = folder / 'preflight.py'
        script.write_text(g.PREFLIGHT_SCRIPT)
        before = snapshot(cache)
        print('BEGIN', index, time.time(), before, flush=True)
        report = g.execute(script, folder, h, 'preflight')
        after = snapshot(cache)
        summary = {k:report.get(k) for k in ('ok','gpu','gpu_fallback','seconds','render_seconds',
                   'last_stage','error','problems','settings','video')}
        summary.update(cache_before=before, cache_after=after, finished=time.time())
        (folder/'summary.json').write_text(json.dumps(summary, indent=2))
        print('END', index, json.dumps(summary), flush=True)
        print('STAGES', index, json.dumps(report.get('stage_events', [])), flush=True)
        if not report['ok']:
            print('TAIL', report.get('blender_log_tail','')[-1400:], flush=True)
        good = good and report['ok'] and bool(report.get('gpu'))
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main())
