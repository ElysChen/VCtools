"""Isolated E1-E5 CPU and video checks. No project imports."""
import sys, os, json, time, subprocess, resource, shutil, statistics
from pathlib import Path
t0=time.monotonic()
import bpy, _cycles, imageio_ffmpeg, minisweagent, litellm, yaml, jinja2, PIL, openai
from importlib.metadata import version
from PIL import Image,ImageChops
d=Path(__file__).resolve().parent
target=Path(sys.argv[1]).resolve()
target.mkdir(exist_ok=True,parents=True)
os.chdir(target)
prefix=d/'vcColor'
assert Path(sys.prefix)==prefix and Path(sys.executable).parent==prefix/'bin'
libs=[bpy, imageio_ffmpeg,minisweagent,litellm,yaml,jinja2,PIL,openai]
assert all(Path(m.__file__).resolve().is_relative_to(prefix) for m in libs)
assert bpy.app.build_options.cycles and _cycles.with_openimagedenoise
env=dict(prefix=sys.prefix,python=sys.executable,modules={m.__name__:m.__file__ for m in libs},blender=bpy.app.version_string,oidn=_cycles.with_openimagedenoise,ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),ffprobe=shutil.which('ffprobe'))
assert env['ffprobe'] and Path(env['ffmpeg']).exists()
Path('environment.json').write_text(json.dumps(env,indent=2))
times={'startup':time.monotonic()-t0}
def record(name,t):
    times[name]=round(time.monotonic()-t,4)
    times['rss_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path('timings.json').write_text(json.dumps(times,indent=2))
    print(name,times[name],flush=True)
bpy.ops.wm.read_factory_settings(use_empty=False)
s=bpy.context.scene
s.render.engine='CYCLES'
c=s.cycles
c.device='CPU'
c.denoiser='OPENIMAGEDENOISE'
c.denoising_use_gpu=False
c.denoising_input_passes='RGB_ALBEDO_NORMAL'
c.samples=1
c.max_bounces=4
c.use_adaptive_sampling=False
s.view_layers[0].cycles.use_denoising=True
r=s.render
r.fps=16
r.fps_base=1
r.threads_mode='FIXED'
r.threads=8
r.resolution_percentage=100
s.frame_start=1
s.frame_step=1
cube=bpy.data.objects['Cube']
cube.data.materials.clear()
m=bpy.data.materials.new('Red')
m.use_nodes=True
m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(0.9,0.01,0.015,1)
cube.data.materials.append(m)
def render(name,n,w,h,denoise):
    r.resolution_x=w
    r.resolution_y=h
    s.frame_end=n
    cube.animation_data_clear()
    for i,x in [(1,-1.6),(n,1.6)]:
        cube.location.x=x
        cube.keyframe_insert(data_path='location',frame=i)
    c.use_denoising=denoise
    assert c.device=='CPU' and s.render.engine=='CYCLES' and not c.denoising_use_gpu
    assert c.denoiser=='OPENIMAGEDENOISE' and c.use_denoising==denoise
    r.image_settings.file_format='FFMPEG'
    r.ffmpeg.format='MPEG4'
    r.ffmpeg.codec='H264'
    path=Path.cwd()/(name+'.mp4')
    r.filepath=str(path)
    t=time.monotonic()
    assert 'FINISHED' in bpy.ops.render.render(animation=True)
    record(name,t)
    report=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_streams','-show_entries','frame=best_effort_timestamp_time:stream=codec_name,width,height,avg_frame_rate,duration','-of','json',str(path)]))
    info=report['streams'][0]
    assert (info['codec_name'],info['width'],info['height'],info['avg_frame_rate'])==('h264',w,h,'16/1'),info
    assert len(report['frames'])==n and abs(float(info['duration'])-n/16)<.001
    assert all(abs(float(f['best_effort_timestamp_time'])-i/16)<.001 for i,f in enumerate(report['frames']))
    raw=subprocess.check_output([env['ffmpeg'],'-loglevel','error','-xerror','-i',str(path),'-vf','scale=104:60','-pix_fmt','rgb24','-f','rawvideo','-'])
    sz=104*60*3
    assert len(raw)==sz*n
    first=Image.frombytes('RGB',(104,60),raw[:sz])
    last=Image.frombytes('RGB',(104,60),raw[-sz:])
    assert ImageChops.difference(first,last).getbbox()
    assert sum(a>1.5*b and a>1.5*z and a>50 for a,b,z in first.getdata())>10
    first.save(name+'-sample.png')
    print('PASS',name,info,flush=True)
render('short',4,104,60,False)
render('oidn',4,104,60,True)
r.resolution_x,r.resolution_y=832,480
r.image_settings.file_format='PNG'
for state in (False,True):
    c.use_denoising=state
    r.filepath=str(Path.cwd()/('single-'+str(state)+'.png'))
    t=time.monotonic()
    bpy.ops.render.render(write_still=True)
    record('single-'+str(state),t)
if '--quick' not in sys.argv:
    render('full',80,832,480,True)
record('total',t0)
print('ENV_OK',flush=True)
