"""Serial benchmark. Each attempt is bound to a new run ID and input hash."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
R=Path(__file__).resolve().parent
CODE=R/'Video-Coder-RL/uni-agent/examples/video_coder'
if __name__ == '__main__':
    if Path(sys.prefix).resolve() != R/'envs/vcColor' or CODE.resolve() != CODE:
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
    require(s['engine']=='CYCLES' and s['device']==h.get('render_device','CPU') and s['oidn']==h['oidn'] and
         s['denoiser']=='OPENIMAGEDENOISE' and not s['denoising_gpu'] and
         s['spp']==h['final_samples'] and s['bounces']==h['max_bounces'] and s['threads']==h['threads'],
         'Render configuration mismatch')
    source=final/'output.mp4'
    video.verify(source,*h['resolution'],h['frame_count'],h['fps'])
    require(file_sha256(source)==report['video']['sha256']==res['execution']['video']['sha256'],'Video mismatch')
    dest=d/'output.mp4'
    require(not dest.exists() and not dest.is_symlink(),'Refusing stale output')
    tmp=d/'output.part'
    with tmp.open('xb') as out, source.open('rb') as inp: shutil.copyfileobj(inp,out)
    require(file_sha256(tmp)==file_sha256(source),'Copy mismatch')
    tmp.rename(dest)

def configure_api(qwen):
    gpt_key=os.environ.pop('GPT_API_KEY','')
    qwen_key=os.environ.pop('QWEN_API_KEY','')
    if qwen:
        require(qwen_key,'Set QWEN_API_KEY')
        os.environ['GPT_API_BASE']=os.environ.get('QWEN_API_BASE','http://127.0.0.1:18227/v1')
        os.environ['VC_MODEL']='openai/'+os.environ.get('QWEN_MODEL','Qwen3.8-27B').removeprefix('openai/')
    else:
        require(gpt_key,'Set GPT_API_KEY')
    endpoint=os.environ.get('GPT_API_BASE','').strip().rstrip('/')
    url=urlsplit(endpoint)
    local=qwen and url.scheme=='http' and url.hostname in ('127.0.0.1','::1','localhost')
    require((url.scheme=='https' or local) and url.hostname and url.username is None and url.password is None
            and not url.query and not url.fragment and not re.search(r'[\s\\]',endpoint)
            and (url.port is None or url.port>0),
            'Use a trusted HTTPS API base without credentials, query or fragment (loopback HTTP only with --qwen)')
    os.environ['GPT_API_BASE']=endpoint
    require(re.fullmatch(r'openai/[A-Za-z0-9][A-Za-z0-9._:/-]*',os.environ.get('VC_MODEL','')),
            'Set VC_MODEL to openai/<model-id>')
    return qwen_key if qwen else gpt_key

def main():
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--gpu',action='store_true',help='Require Cycles CUDA rendering (default: CPU)')
    ap.add_argument('--preflight-only',action='store_true',help='Test Blender without model calls or samples')
    ap.add_argument('--reconstruction-only',action='store_true',help='Run only static first-frame reconstruction')
    ap.add_argument('--qwen',action='store_true',help='Use Qwen Responses API (QWEN_API_KEY, QWEN_API_BASE, QWEN_MODEL)')
    stages=('enhance','plan','code','repair','preview','finish')
    for stage in stages:
        ap.add_argument(f'--{stage}-effort',choices=('low','medium','xhigh'),help=f'Qwen reasoning effort: {stage}')
    ap.add_argument('--run-id')
    ap.add_argument('ids',nargs='*')
    a=ap.parse_args()
    if a.reconstruction_only and a.preflight_only:
        ap.error('Choose either reconstruction or preflight')
    gpu_options=dict(render_device='GPU',cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES')) if a.gpu else {}
    if a.preflight_only:
        os.environ.update(VC_MODEL='openai/preflight',GPT_API_BASE='http://127.0.0.1')
        harness=g.load_config(V/'configs/teacher.yaml',[V/'configs/gpt_local.yaml'])['harness']
        print(json.dumps(g.blender_preflight({**harness,**gpu_options}),indent=2))
        return
    if not a.run_id or not a.ids or any(not re.fullmatch('0[1-8]',sample) for sample in a.ids):
        ap.error('Provide --run-id and sample IDs 01 to 08')
    efforts={stage:getattr(a,stage+'_effort') for stage in stages if getattr(a,stage+'_effort')}
    if efforts and not a.qwen:
        ap.error('Stage effort flags require --qwen')
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',a.run_id) and len(a.ids)==len(set(a.ids)),'Bad run or IDs')
    require(Path(sys.prefix)==R/'envs/vcColor','Check vcColor environment')
    key=configure_api(a.qwen)
    os.environ['VC_OPENVID_ROOT']=str(benchmark_root())
    base=R/'our_bmk'/a.run_id
    require(base.resolve()==base,'Unexpected output location')
    require(not base.exists(),'Use a fresh run ID')
    base.mkdir(exist_ok=False)
    overlays=[V/'configs/gpt_local.yaml']
    if a.gpu:
        gpu_config=base/'gpu.json'
        save(gpu_config,{'harness':gpu_options})
        overlays.append(gpu_config)
    if a.qwen:
        overlays.append(V/'configs/qwen_local.yaml')
    if efforts:
        policy=base/'stage_efforts.json'
        save(policy,{'stage_efforts':efforts})
        overlays.append(policy)
    cfg=g.load_config(V/'configs/teacher.yaml',overlays)
    if a.reconstruction_only:
        os.environ['OPENAI_API_KEY']=key
    else:
        fp=g.fingerprint(cfg)
        marker=base/'preflight.json'
        report=g.blender_preflight(cfg['harness'])
        save(marker,dict(fingerprint=fp,report=report))
    failures=[]
    for n in a.ids:
        d=base/n
        d.mkdir()
        print('START',n,flush=True)
        try:
            tasks=d/'tasks.json'
            save(tasks,[benchmark_record(n)])
            task,=load_tasks(tasks,benchmark=True)
            if a.reconstruction_only:
                task_dir=g.task_dir_for(d/'run',task.id)
                (task_dir/'workspace').mkdir(parents=True)
                summary={}
                submitted=g.reconstruct(task,cfg,task_dir,g.CallBudget(0),summary)
                require(submitted, f"Reconstruction failed: {summary.get('exit_status')}")
                print('RECONSTRUCTED',n,task_dir,flush=True)
                continue
            cmd=[sys.executable,'-B','-u','-m','video_coder_harness.generate','--tasks',str(tasks),
              '--output',str(d/'run'),*[arg for path in overlays for arg in ('--overlay',str(path))],'--workers','1',
              '--benchmark','--batch-preflight',str(marker)]
            env={k:os.environ[k] for k in ('HOME','TMPDIR','XDG_CACHE_HOME','VC_COLOR_ROOT','VC_OPENVID_ROOT','GPT_API_BASE','VC_MODEL','PATH','PYTHONPATH',
              'PYTHONDONTWRITEBYTECODE','PYTHONNOUSERSITE','PYTHONSAFEPATH','LITELLM_LOCAL_MODEL_COST_MAP',
              'MSWEA_SILENT_STARTUP','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT') if k in os.environ}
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
    if failures:
        print('Failures',failures,'Not started',[n for n in a.ids if not (base/n).exists()])
        sys.exit(1)
if __name__=='__main__': main()
