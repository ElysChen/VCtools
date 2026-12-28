"""Serial benchmark. Each attempt is bound to a new run ID and input hash."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit
R=Path(__file__).resolve().parent
CODE=R/'Video-Coder-RL/uni-agent/examples/video_coder'
if __name__ == '__main__':
    if Path(sys.prefix).resolve() != R/'envs/CGUA' or CODE.resolve() != CODE:
        sys.exit('Use this project’s run_our_bmk.sh')
    runtime=R/'envs/runtime'
    for var,subdir in [('HOME','home'), ('TMPDIR','tmp'), ('XDG_CACHE_HOME','cache')]:
        if Path(os.environ.get(var, '')).resolve() != runtime/subdir:
            sys.exit('Use this project’s run_our_bmk.sh to set private runtime paths')
    sys.path.insert(0, str(CODE))
from video_coder_harness import generate as g, video
from video_coder_harness.tasks import benchmark_record,benchmark_root,load_tasks,file_sha256,input_hash
from video_coder_harness.agent import clean
V=g.PROJECT_ROOT
if V != CODE:
    raise RuntimeError('Unexpected harness location')
def read(p):
    return json.loads(p.read_text())

def save(p,data):
    with p.open('x') as f:
        json.dump(clean(data),f,indent=2,ensure_ascii=False)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def publish(d,task,cfg,rc):
    run=d/'run'
    td=run/'tasks'/task.id
    manifest=read(run/'manifest.json')
    res=read(td/'result.json')
    require(rc==0 and read(run/'summary.json')['all_selected_tasks']=={'accepted':1},'Batch process failed')
    require(manifest['fingerprint']==g.fingerprint(cfg) and manifest['inputs']==[input_hash(task)] and
            manifest['tasks_sha256']==file_sha256(d/'tasks.json'),'Fingerprint mismatch')
    require(res['status']=='accepted' and res['exit_status']=='Submitted' and res['static_check']['ok']
            and res['execution']['ok'],'Task was not accepted')
    traj=read(td/'traj.json')
    require(traj['extensions']['input_sha256']==input_hash(task) and
            read(td/'task.json')==dict(id=task.id,prompt=task.prompt,images=task.images,meta=task.meta),
            'Original input mismatch')
    proof=g.audit(task,cfg,td,traj,res['enhancement'])
    require(traj['extensions']['validation']==proof and traj['extensions']['status']=='accepted','Invalid trajectory')
    final=td/'final_run'
    report=read(final/'report.json')
    require(report['vc_tools_sha256']==res['execution']['vc_tools_sha256']==proof['artifacts']['vc_tools_sha256'],
            'Final library mismatch')
    require(report['mode']=='final' and report['ok'] and report['scene']['camera'] and
            (final/'preview.png').is_file(),'Missing report or camera')
    require(all(file_sha256(p)==proof['script_sha256']==report['script_sha256'] for p in
                (td/'final_script.py',final/'main.py')),'Script changed')
    h=cfg['harness']
    s=report['settings']
    require(s['engine']=='CYCLES' and s['oidn']==h['oidn'] and
         s['denoiser']=='OPENIMAGEDENOISE' and not s['denoising_gpu'] and
         s['spp']==h['final_samples'] and s['bounces']==h['max_bounces'] and s['threads']==h['threads'],
         'Render configuration mismatch')
    from video_coder_harness.gpu_render import check_device
    check_device(h,report)
    if report.get('gpu'):
        require(res['execution']['gpu']==report['gpu'], 'GPU report mismatch')
    source=final/'output.mp4'
    video.verify(source,*h['resolution'],h['frame_count'],h['fps'])
    require(file_sha256(source)==report['video']['sha256']==res['execution']['video']['sha256'],'Video mismatch')
    dest=d/'output.mp4'
    require(not dest.exists() and not dest.is_symlink(),'Refusing stale output')
    tmp=d/'output.part'
    with tmp.open('xb') as out, source.open('rb') as inp: shutil.copyfileobj(inp,out)
    require(file_sha256(tmp)==file_sha256(source),'Copy mismatch')
    tmp.rename(dest)

def start_clock():
    return time.monotonic(), datetime.now(timezone.utc).isoformat()


def finish_clock(directory, clock):
    started, utc = clock
    record = dict(started_utc=utc, finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=round(time.monotonic()-started, 3),
                  published=(directory/'output.mp4').is_file(),
                  trajectory_saved=any((directory/'run/tasks').glob('*/traj.json')))
    reports = list((directory/'run/tasks').glob('*/workspace/previews/*/report.json'))
    reports += list((directory/'run/tasks').glob('*/final_run/report.json'))
    record["renders"] = []
    for path in sorted(reports):
        try:
            data = read(path)
        except (ValueError, OSError):
            continue
        if data.get("gpu_fallback"):
            print(path.relative_to(directory), data["gpu_fallback"], flush=True)
        record["renders"].append(dict(path=str(path.relative_to(directory)),
                                      device=data.get("settings",{}).get("device"),
                                      warning=data.get("gpu_fallback")))
    save(directory/'timing.json', record)
    print('TIMING', directory.name, json.dumps(record), flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-id',required=True)
    ap.add_argument('--batch-relay-port', type=int, help='Astra Batch only, private loopback CONNECT port')
    ap.add_argument('ids',nargs='+',choices=[f'{n:02}' for n in range(1,9)])
    a=ap.parse_args()
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',a.run_id) and len(a.ids)==len(set(a.ids)),'Bad run or IDs')
    require(Path(sys.prefix)==R/'envs/CGUA' and os.environ.get('OPENAI_API_KEY'),'Check CGUA and API configuration')
    endpoint=os.environ.get('GPT_API_BASE','').strip().rstrip('/')
    url=urlsplit(endpoint)
    require(url.scheme=='https' and url.hostname and url.username is None and url.password is None
            and not url.query and not url.fragment and not re.search(r'[\s\\]',endpoint)
            and (url.port is None or url.port>0),
            'Use a trusted HTTPS API base without credentials, query or fragment')
    if a.batch_relay_port is not None:
        require(endpoint == 'https://aihub-batch.prod.shu.team/v1' and 1024 <= a.batch_relay_port <= 65535,
                'Expected Astra Batch and an unprivileged loopback port')
    os.environ['GPT_API_BASE']=endpoint
    require(re.fullmatch(r'openai/[A-Za-z0-9][A-Za-z0-9._:/-]*',os.environ.get('VC_MODEL','')),
            'Set VC_MODEL to openai/<model-id>')
    os.environ['VC_OPENVID_ROOT']=str(benchmark_root())
    key=os.environ.pop('OPENAI_API_KEY')
    base=R/'our_bmk'/a.run_id
    require(base.resolve()==base,'Unexpected output location')
    require(not base.exists(),'Use a fresh run ID')
    base.mkdir(exist_ok=False)
    os.environ["VC_CUDA_CACHE_ID"] = a.run_id
    cfg=g.load_config(V/'configs/teacher.yaml',[V/'configs/gpt_local.yaml'])
    fp=g.fingerprint(cfg)
    marker=base/'preflight.json'
    report=g.blender_preflight(cfg['harness'])
    save(marker,dict(fingerprint=fp,report=report))
    failures=[]
    for n in a.ids:
        clock=start_clock()
        d=base/n
        d.mkdir()
        print('START',n,flush=True)
        try:
            tasks=d/'tasks.json'
            save(tasks,[benchmark_record(n)])
            task,=load_tasks(tasks,benchmark=True)
            cmd=[sys.executable,'-B','-u','-m','video_coder_harness.generate','--tasks',str(tasks),
              '--output',str(d/'run'),'--overlay',str(V/'configs/gpt_local.yaml'),'--workers','1',
              '--benchmark','--batch-preflight',str(marker)]
            env={k:os.environ[k] for k in ('HOME','TMPDIR','XDG_CACHE_HOME','VC_COLOR_ROOT','VC_RENDER_DEVICE','VC_CUDA_CACHE_ID','CUDA_VISIBLE_DEVICES','VC_OPENVID_ROOT','GPT_API_BASE','VC_MODEL','PATH','PYTHONPATH',
              'PYTHONDONTWRITEBYTECODE','PYTHONNOUSERSITE','PYTHONSAFEPATH','LITELLM_LOCAL_MODEL_COST_MAP',
              'MSWEA_SILENT_STARTUP','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT') if k in os.environ}
            if a.batch_relay_port is not None:
                env['HTTPS_PROXY']=f'http://127.0.0.1:{a.batch_relay_port}'
            env['OPENAI_API_KEY']=key
            with (d/'run.log').open('x') as log, subprocess.Popen(cmd,env=env,cwd=V,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
                for line in proc.stdout:
                    line=line.replace(key,'[redacted]')
                    if re.search(r'authorization|api.key|bearer|sk-[a-zA-Z0-9_-]{6,}',line,re.I): line='[filtered]\n'
                    log.write(line[:2048])
                    log.flush()
                rc=proc.wait()
            require(benchmark_record(n)==read(tasks)[0],'Input changed')
            publish(d,task,cfg,rc)
            print('ACCEPTED',n,flush=True)
        except Exception as e:
            failures.append(n)
            print('FAILED',n,type(e).__name__,flush=True)
            with (d/'run.log').open('a') as log: print('Publication failed:',type(e).__name__,str(e).replace(key,'[redacted]')[:300],file=log)
            path=d/'run/tasks'/('openvid_'+n)/'result.json'
            if not path.exists() or read(path)['exit_status'] in g.FATAL_ERRORS: break
        finally:
            finish_clock(d,clock)
    if failures:
        print('Failures',failures,'Not started',[n for n in a.ids if not (base/n).exists()])
        sys.exit(1)
if __name__=='__main__': main()
