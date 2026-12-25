"""Validated Cycles previews and independent final renders."""
import os, json, sys, tempfile, time, subprocess, base64, uuid
from pathlib import Path
from video_coder_harness import video
from video_coder_harness.artifact_versions import library_digest
from video_coder_harness.execution_policy import child,digest
from video_coder_harness.static_check import check_file

RUN_BPY=Path(__file__).with_name('run_bpy.py')
def render_diagnostics(report, log, *, keep_tail=False):
    events = []
    for line in log.splitlines():
        if not line.startswith("VC_STAGE "):
            continue
        try:
            entry = json.loads(line[9:])
        except ValueError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("stage"), str):
            events.append(entry)
    report["stage_events"] = events[-256:]
    report["last_stage"] = events[-1]["stage"] if events else "launch"
    if keep_tail:
        report["blender_log_tail"] = log[-6000:]


def content_problems(stats,scene):
    issues=[]
    if sum(v<2 for v in stats['std'])>len(stats['std'])/2: issues.append('Mostly blank image')
    diff=max(stats['diff'],default=0)
    moving=scene['animated_objects'] or scene['camera_motion'] or scene.get('moving_mesh_positions')
    if diff<(.18 if moving else 1.2): issues.append('No clear visible motion in sampled frames')
    if not scene['camera']: issues.append('Missing camera')
    return issues

def execute(script,cwd,harness,mode='final'):
    started=time.monotonic()
    wd=Path(cwd).resolve()
    script=Path(script).resolve()
    h=dict(harness)
    h.setdefault('vc_tools_sha256',library_digest())
    preview=mode=='preview'
    pre=mode=='preflight'
    output=wd/'previews'/uuid.uuid4().hex[:12] if preview else wd
    output.mkdir(parents=True,exist_ok=True)
    report=dict(ok=False,mode=mode,script=script.name,script_sha256=digest(script),problems=[])
    report['directory']=str(output.relative_to(wd))
    limit=h['final_render_timeout' if mode=='final' else mode+'_timeout']
    report['timeout']=limit
    try:
        if h['vc_tools_sha256']!=library_digest():
            raise ValueError('Library changed since initialization')
        if not pre:
            check=check_file(script)
            if not check['ok']: raise ValueError('Static check failed: '+str(check['errors']))
        old=set(output.iterdir())
        if not preview and (output/h['output_video']).exists(): raise ValueError('Existing video in fresh output')
        with tempfile.TemporaryDirectory() as td:
            res=Path(td)/'execution.json'
            stage=Path(td)/'frames'
            stage.mkdir()
            cmd=[h['bpy_python'],str(RUN_BPY),str(script),str(stage),str(res),mode,json.dumps(h)]
            env = {'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'}
            if 'cuda_visible_devices' in h:
                env['CUDA_VISIBLE_DEVICES'] = h['cuda_visible_devices']
            if h.get('render_device') == 'GPU' and h.get('cuda_cache_id'):
                env['VC_CUDA_CACHE_ID'] = h['cuda_cache_id']
            try:
                rc,log=child(cmd,limit,env,wd,group=not preview)
            except subprocess.TimeoutExpired as e:
                render_diagnostics(report,(e.output or b'').decode('utf-8','replace'),keep_tail=True)
                raise
            render_diagnostics(report,log,keep_tail=pre or bool(rc))
            if not res.exists(): raise RuntimeError(f'Blender rc={rc}: '+log[-900:])
            run=json.loads(res.read_text())
            report.update({k:v for k,v in run.items() if k!='ok'})
            if rc or not run['ok']:
                raise ValueError(run.get('error_summary') or run.get('traceback','Renderer failed')[-1800:])
            if run.get('vc_tools_sha256')!=h['vc_tools_sha256'] or library_digest()!=h['vc_tools_sha256']:
                raise ValueError('Renderer library mismatch')
            expected_names=({f'frame-{i:03}.jpg' for i in run['preview_frames']} if preview else {h['output_video']})
            if {p.name for p in stage.iterdir()}!=expected_names: raise ValueError('Unexpected render output')
            for item in stage.iterdir():
                dst=output/item.name
                if item.is_symlink() or not item.is_file() or dst.exists(): raise ValueError('Invalid product')
                item.rename(dst)
        actual=report['settings']
        if actual['engine']!='CYCLES' or actual['denoising_gpu'] or actual['oidn']!=(False if pre else h['oidn']):
            raise ValueError('Invalid device, engine or denoising')
        from .gpu_render import check_device
        check_device(h,report)
        n=4 if pre else h['frame_count']
        if actual['frames']!=[1,n] or actual['step']!=1 or actual['fps']!=h['fps']: raise ValueError('Invalid timebase')
        if preview:
            expected=[1+round(k*(n-1)/(h['preview_frames']-1)) for k in range(h['preview_frames'])]
            if report['preview_frames']!=expected: raise ValueError('Wrong preview frame numbers')
            paths=[output/f'frame-{i:03}.jpg' for i in expected]
            from PIL import Image
            for p in paths:
                with Image.open(p) as im:
                    if im.size!=(416,240): raise ValueError('Wrong preview size')
            stats=video.inspect_images(paths)
        else:
            paths=[output/h['output_video']]
            w,height=(104,60) if pre else h['resolution']
            report['video'],stats=video.verify(paths[0],w,height,n,h['fps'])
            report['video']['sha256']=digest(paths[0])
        if set(output.iterdir())-old!=set(paths) or any(p.is_symlink() for p in paths): raise ValueError('Unexpected output files')
        if digest(script)!=report['script_sha256']: raise ValueError('Script changed during render')
        report['frame_stats']=stats
        report['problems']=content_problems(stats,report['scene'])
        if mode=='final' and not video.contact_sheet(paths[0],output/'preview.png',[0,n//3,2*n//3,n-1]):
            raise ValueError('Contact sheet failed')
        report['ok']=not report['problems']
    except subprocess.TimeoutExpired as e:
        report.update(error=f'{mode} timeout {e.timeout}s',timeout_stage=mode)
    except Exception as exc:
        report['error']=str(exc)[-2200:]
    report['seconds']=round(time.monotonic()-started,3)
    if report.get('gpu_fallback') and not preview:
        print(report['gpu_fallback'],file=sys.stderr,flush=True)
    (output/'report.json').write_text(json.dumps(report,indent=2))
    return report

def main():
    h=json.loads(os.environ['VCSFT_HARNESS'])
    repo=Path(__file__).resolve().parents[5]
    if repo not in Path.cwd().parents or Path(h['bpy_python']).resolve()!=repo/'envs/bpy-python':
        sys.exit('Unexpected preview workspace or interpreter')
    r=execute(sys.argv[1],Path.cwd(),h,'preview')
    keys=['vc_tools_sha256','script_sha256','seconds','ok','directory','timeout_stage','timeout']
    print('VC_REPORT '+json.dumps({k:r[k] for k in keys if k in r}))
    if r.get('gpu_fallback'): print(r['gpu_fallback'])
    print('PREVIEW OK' if r['ok'] else 'PREVIEW FAILED',r.get('error',''),r['problems'])
    if r.get('scene'):
        s=r['scene']
        print('settings',r['settings'],'image statistics',r.get('frame_stats'))
        print('scene',json.dumps({k:s[k] for k in ('objects_by_type','n_faces_evaluated','camera','lights','materials','animated_objects','mesh_origins_out_of_camera_view','moving_mesh_positions')})[:4600])
    if r.get('frame_stats'):
        print('rendered frames (preview):')
        for frame in r['preview_frames']:
            url='data:image/jpeg;base64,'+base64.b64encode((Path(r['directory'])/f'frame-{frame:03}.jpg').read_bytes()).decode()
            print(f'Frame {frame} (t = {(frame-1)/h["fps"]:.4f} s):')
            print(f'<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>{url}</MSWEA_MULTIMODAL_CONTENT>')
    sys.exit(0 if r['ok'] else 1)
if __name__=='__main__': main()
