"""Synthetic tests only. Never reads benchmark samples."""
import os,sys,time,json,statistics,subprocess,tempfile,resource,shutil
from pathlib import Path
from video_coder_harness.blender_exec import execute,content_problems
from video_coder_harness.video import inspect_images
from video_coder_harness.execution_policy import isolate
R=Path(__file__).resolve().parents[1]
fixture="import bpy\ns=bpy.context.scene\ncube=bpy.data.objects[\"Cube\"]\ncube.data.materials.clear()\nm=bpy.data.materials.new(\"Vermilion\")\nm.use_nodes=True\nm.node_tree.nodes.get(\"Principled BSDF\").inputs[\"Base Color\"].default_value=(.8,.01,.01,1)\ncube.data.materials.append(m)\nfor i,x in [(1,-1.6),(s.frame_end,1.6)]:\n    cube.location.x=x\n    cube.keyframe_insert(data_path=\"location\",frame=i)\ns.camera=bpy.data.objects[\"Camera\"]\n"+"""
nodes=m.node_tree.nodes
shader=nodes.get('Principled BSDF')
shader.inputs['Roughness'].default_value=.22
noise=nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value=33
ramp=nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color=(.2,.01,.005,1)
ramp.color_ramp.elements[1].color=(1,.64,.05,1)
m.node_tree.links.new(noise.outputs['Fac'],ramp.inputs['Fac'])
m.node_tree.links.new(ramp.outputs['Color'],shader.inputs['Base Color'])
bpy.ops.mesh.primitive_plane_add(size=16,location=(0,0,-1.1))
bpy.ops.mesh.primitive_uv_sphere_add(radius=.7,location=(2,2,0))
bpy.context.object.data.materials.append(m)
"""
def bench(d):
    t0=time.monotonic()
    import bpy
    from video_coder_harness.renderer import setup
    from PIL import Image,ImageChops,ImageStat
    import itertools,io
    s=bpy.context.scene
    init=time.monotonic()-t0
    s.frame_end=80
    s.render.fps=16
    ts=time.monotonic()
    exec(fixture,{'bpy':bpy})
    build=time.monotonic()-ts
    table=[]
    for mode,k,denoise in itertools.product(('preview','final'),(4,8,16,32),(False,True)):
        profile=setup(s,dict(frame_count=80,fps=16,threads=8,max_bounces=4,preview_width=416,
                        resolution=(832,480),oidn=denoise,preview_samples=k,final_samples=k),mode)
        s.render.image_settings.file_format='PNG'
        times=[]
        cpu=[]
        frames=[]
        for i in (38,39,40,41):
            s.frame_set(i)
            path=d/f'{mode}-{k}-{int(denoise)}-{i}.png'
            s.render.filepath=str(path)
            t,c=time.monotonic(),time.process_time()
            bpy.ops.render.render(write_still=True)
            times.append(time.monotonic()-t)
            cpu.append(time.process_time()-c)
            frames.append(path)
        t=time.monotonic()
        subprocess.run(['ffmpeg','-loglevel','error','-framerate','16','-start_number','38','-i',
                        str(d/f'{mode}-{k}-{int(denoise)}-%d.png'),'-c:v','libx264','-threads','4','-pix_fmt','yuv420p','-f','null','-'],check=True)
        encode=time.monotonic()-t
        row=dict(init_seconds=init,build_seconds=build,config=profile,warmup=times[0],wall=statistics.median(times[1:]),cpu=statistics.median(cpu[1:]),
                 sequence_seconds=sum(times)+encode,encode=encode,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 stats=inspect_images(frames[1:]))
        table.append(row)
        (d/'timings.json').write_text(json.dumps(table,indent=2))
        print('PROFILE',mode,k,denoise,row['wall'],flush=True)
    print('BENCH_OK',flush=True)
    os._exit(0)

def run(d):
    from video_coder_harness.generate import load_config
    from video_coder_harness.execution_policy import allowed_command
    from video_coder_harness.models import split_images
    h=load_config('configs/teacher.yaml',['configs/gpt_local.yaml'])['harness']
    for name,source in [('moving',fixture),('static',fixture+'\ncube.animation_data_clear()\n'),('black',fixture+'\nfor ob in s.objects:\n    if ob.type=="MESH": ob.hide_render=True\n'),('camera',fixture+'\ncube.animation_data_clear()\nfor i,x in [(1,0),(80,2)]:\n    s.camera.location.x=x\n    s.camera.keyframe_insert(data_path="location",frame=i)\n'),('grey',fixture.replace('(.2,.01,.005,1)','(.1,.1,.1,1)').replace('(1,.64,.05,1)','(.4,.4,.4,1)'))]:
        work=d/name
        work.mkdir()
        p=work/'main.py'
        p.write_text(source)
        rc,out,detail=allowed_command('check_script main.py',work,h,30)
        assert not rc,out
        rc,out,detail=allowed_command('run_blender main.py',work,h,1200)
        print(name,rc,out[:200],detail,flush=True)
        assert (rc==0)==(name not in ('black','static')),out[:800]
        if rc==0: assert len(split_images(out)[1])==8
        if name=='moving':
            full=d/'full'
            full.mkdir()
            shutil.copy(p,full/p.name)
            r=execute(full/p.name,full,h,'final')
            print('FULL',r.get('error'),r['problems'],r['seconds'],flush=True)
            assert r['ok'] and r['video']['n_frames']==80
            prev=json.loads((work/detail['directory']/'report.json').read_text())
            assert prev['scene']['moving_mesh_positions']==r['scene']['moving_mesh_positions']
    print('COLOR_TESTS_OK',flush=True)
if __name__=='__main__':
    d=Path(sys.argv[2]).resolve()
    d.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='bench':
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
        bench(d)
    else: run(d)
