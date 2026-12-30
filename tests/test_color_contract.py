"""Offline integration tests, with synthetic inputs, models and workspaces only."""
import json,os,sys,subprocess,time
from pathlib import Path
from unittest.mock import patch
from PIL import Image
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R),str(R/'tests')]
import run_our_bmk as batch
from test_color_render import fixture
from video_coder_harness import generate as g
from video_coder_harness.models import VisualResponseModel
from video_coder_harness.tasks import benchmark_record,validate_record,load_tasks,input_hash
from video_coder_harness.execution_policy import allowed_command
from video_coder_harness.static_check import check_source
from video_coder_harness.blender_exec import execute

def denied(fn,typ=ValueError):
    try: fn()
    except typ: return
    raise AssertionError('Unexpected success')
def command_checks(w,h):
    def run(cmd):
        rc,out,_=allowed_command(cmd,w,h,30)
        assert rc==0
        return out
    p=w/'main.py'
    p.write_text('a\n\n    b\nc\n')
    full=run('nl -ba main.py').splitlines()
    assert run('nl -ba main.py 2 99').splitlines()==full[1:]
    assert run('nl -ba main.py 1 1').splitlines()==full[:1]
    assert run("sed -n '2,3p' main.py")=='\n    b\n'
    assert run("nl -ba main.py | sed -n '2,3p'").splitlines()==full[1:3]
    for edit,delta,total in (('1,2cA\\\nB\\\nC',1,5),('3cX',0,5),('2,4d',-3,2)):
        out=run(f"sed -i '{edit}' main.py")
        assert f'Line offset: {delta:+d}\nCurrent file length: {total}' in out,out
    assert p.read_text()=='A\nc\n'
    run("printf 'import bpy\\nimport os\\nimport math\\n' > main.py")
    run("sed -i '3a import mathutils' main.py")
    assert p.read_text().endswith("import math\nimport mathutils\n")
    run(r"sed -i 's/^import math$/import math\nimport mathutils/' main.py")
    assert p.read_text().count("import mathutils")==2
    out=run("cat > main.py <<'EOF'\n"+fixture+"\nEOF\ncheck_script main.py && echo done")
    assert 'STATIC CHECK PASSED' in out and 'done\n' in out and 'main.py (- old, + new)' in out, out
    assert run("echo ok > note && cat note")=="ok\n"
    assert run("cat note; rm note")=="ok\n"
    with patch.dict(os.environ,OPENAI_API_KEY='private-canary'):
        assert 'private-canary' not in run('env')
    assert run("echo 'VC_REPORT {}'")=="VC_REPORT {}\n"
    denied(lambda:allowed_command('sleep 10',w,h,.3),subprocess.TimeoutExpired)

def test(d):
    d.mkdir()
    cfg=g.load_config(batch.V/'configs/teacher.yaml',[batch.V/'configs/gpt_local.yaml'])
    h=cfg['harness']
    assert (h['preflight_timeout'],h['preview_timeout'],cfg['environment']['timeout'],
            cfg['agent']['wall_time_limit_seconds'],h['final_render_timeout'])==(120,1200,1500,10800,7200)
    assert cfg['model']['model_kwargs']['reasoning_effort']=='high'
    assert h['frame_count']==h['max_frame_count']==81
    assert h['fps']==16 and h['resolution']==[832,480]
    root=d/'synthetic'
    w=root/'01'
    w.mkdir(parents=True)
    (w/'prompt.txt').write_text('Move the cube to the right.')
    img=w/'first_frame.png'
    denied(lambda:benchmark_record('01',root))
    Image.new('RGB',(64,64),'red').save(img)
    rec=benchmark_record('01',root)
    validate_record(rec,root)
    for bad in (dict(rec,image='x'),dict(rec,first_frame='foreign.png'),dict(rec,prompt='')):
        denied(lambda:validate_record(bad,root))
    path=d/'tasks.json'
    batch.save(path,[rec])
    task,=load_tasks(path)
    fp=input_hash(task)
    Image.new('RGB',(64,64),'orange').save(img)
    assert fp!=input_hash(task)
    from video_coder_harness.agent import harness_violation
    for cmd in ['cat ../x','env','cat /home/example/key','which run_blender']:
        assert harness_violation(cmd,[],str(w))
    for cmd in ['check_script main.py && pwd', "sed -i '3a import mathutils' main.py",
                r"sed -i 's/^import math$/import math\nimport mathutils/' main.py"]:
        assert not harness_violation(cmd,[],str(w))
    for tail in ['import os','import numpy','bpy.ops.render.render()','s.frame_end=10','open("file")']:
        assert not check_source(fixture+'\n'+tail)['ok']
    assert '832x480' in g.render_prompts(cfg,task)['instance_template']
    command_checks(w,h)
    p=w/'main.py'
    p.write_text(fixture)
    for mode in ('preflight','preview','final'):
        r=execute(p,w,{**h,('final_render_timeout' if mode=='final' else mode+'_timeout'):0.025},mode)
        assert r.get('timeout_stage')==mode,r
        print(mode,r['seconds'],r['error'])
    denied(lambda:allowed_command('run_blender main.py',w,h,.02),subprocess.TimeoutExpired)
    print('shell timeout OK')
    p.write_text(fixture+'\nraise ValueError("synthetic fail")\n')
    r=execute(p,w,h,'preview')
    assert not r['ok'] and 'synthetic fail' in r['error'],r
    (w/'output.mp4').write_text('stale')
    assert 'Existing video' in execute(p,w,h,'final')['error']
    print('negative tests OK')
    h.update(frame_count=8,max_frame_count=8,resolution=[208,120],final_samples=1)
    model=g.get_model(config=dict(cfg['model']))
    assert isinstance(model,VisualResponseModel)
    class Response(dict):
        __getattr__=dict.get
        def model_dump(self,**kw): return dict(self)
    submit='echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
    commands=['env',"cat > main.py <<'EOF'\n"+fixture+'\nEOF','check_script main.py','run_blender main.py',
              "cat >> main.py <<'EOF'\n# changed\nEOF",submit,'restore_last_good',submit,
              'check_script main.py','check_script main.py && run_blender main.py',submit]
    from test_prompt_enhance import enhanced
    from copy import deepcopy
    source="""import bpy
import vc_tools as vc
import math
from mathutils import Vector
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
bpy.ops.object.camera_add(location=(0,-4,2.2))
cam = bpy.context.object
cam.rotation_euler=(Vector((0,0,.5))-cam.location).to_track_quat("-Z","Y").to_euler()
scene.camera=cam
bpy.ops.object.light_add(type="AREA", location=(1,-2,4))
light=bpy.context.object
light.data.energy=450
light.data.size=3
blue=vc.create_ceramic(color='387BB5',roughness=2)
base=vc.on_plane((.5,.65),(0,0,0),(0,0,1),camera=cam)
vessel=vc.lathe([(0,0),(.45,0),(.6,.5),(.4,1),(.36,1),(.55,.5),(.4,.05),(0,.05)],material=blue,location=base)
rest=[v.co.copy() for v in vessel.data.vertices]
def wave_vertices(frame):
    phase=2*math.pi*(frame-scene.frame_start)/max(1,scene.frame_end-scene.frame_start)
    return [(x+.30*z*math.sin(phase),y,z) for x,y,z in rest]
vc.morph_track(vessel,wave_vertices,step=2)
def bend(f):
    x=vc.interpolate([(1,0),(8,.35)],f)
    return [(0,0,0),(x,0,1)]
arc=vc.sweep_track(bend,[.05,.02],material=blue)
"""
    scene_commands=["cat > main.py <<'EOF'\n"+source+"EOF",'check_script main.py','run_blender main.py',
                    """sed -i '16cblue=vc.create_ceramic(color="387BB5",roughness=.32)' main.py""",
                    'nl -ba main.py 15 17','check_script main.py','run_blender main.py',
                    "cat >> main.py <<'EOF'\ndisc=vc.lathe([(0,0),(.2,0),(.2,.1)],material=blue,location=(-.7,0,0))\nEOF",
                    submit,'check_script main.py','check_script main.py && run_blender main.py',submit]
    seen=[]
    def query(messages,**kw):
        assert 'extra' not in messages[-1]
        if commands is scene_commands and len(seen)==3:
            feedback=json.loads(messages[-1]['output'])
            assert feedback['returncode']!=0 and 'main.py:16' in feedback['output'],feedback
            assert 'vc.create_ceramic' in feedback['output'] and 'roughness' in feedback['output']
            assert not feedback['turn_budget']['can_submit']
        if seen and seen[-1]=='run_blender main.py' and isinstance(messages[-1]['output'],list):
            parts=messages[-1]['output']
            assert json.loads(parts[0]['text'])['turn_budget']['can_submit']
            assert sum(p['type']=='input_image' for p in parts)==8
        cmd=commands[len(seen)]
        seen.append(cmd)
        output=[dict(type='function_call',name='bash',arguments=json.dumps(dict(command=cmd)),
                     call_id='c'+str(len(seen)))]
        if commands is scene_commands and len(seen)==len(commands)-1:
            output.append(dict(type='function_call',name='bash',arguments=json.dumps(dict(command='wc -l main.py')),
                               call_id='after-preview'))
        return Response(object='response',status='completed',output=output)
    os.environ['OPENAI_API_KEY']=os.urandom(24).hex()  # Ephemeral value for the redaction test only.
    run=d/'run'
    run.mkdir()
    pre=g.blender_preflight(h)
    g.write_manifest(run,cfg,path,[task],pre)
    with patch.object(model,'describe',side_effect=lambda messages:enhanced('一只蓝色杯子。')),patch.object(g,'get_model',return_value=model),patch.object(model,'_query',side_effect=query),patch.object(model,'_calculate_cost',return_value={'cost':0.0}):
        r=g.run_task(task,cfg,run,g.CallBudget(15))
        print('end to end',r['status'],r['exit_status'],r['error'],r['n_calls'],r['n_blocked'])
        assert r['status']=='accepted' and seen==commands and r['n_blocked']==3,str(r)[:1200]
        denied(lambda:g.run_task(task,cfg,run,g.CallBudget(1)),FileExistsError)
        cfg['agent']['wall_time_limit_seconds']=1
        def slow(messages):
            time.sleep(1.1)
            return dict(object='response',output=[],extra={'actions':[dict(command='env',tool_call_id='blocked')]})
        with patch.object(model,'query',side_effect=slow):
            timed=g.run_task(task,cfg,d/'limit',g.CallBudget(1))
            assert timed['exit_status']=='TimeExceeded',timed
            print('agent timeout',timed['seconds'])
        cfg['agent']['wall_time_limit_seconds']=10800
        with patch.object(model,'query',side_effect=RuntimeError(os.environ['OPENAI_API_KEY'])):
            err=g.run_task(task,cfg,d/'failure',g.CallBudget(1))
            assert err['status']=='error'
    batch.save(run/'summary.json',dict(all_selected_tasks={'accepted':1}))
    batch.publish(d,task,cfg,0)
    denied(lambda:batch.publish(d,task,cfg,0))
    denied(lambda:batch.publish(d,task,cfg,1))
    traj=batch.read(run/'tasks'/task.id/'traj.json')
    assert [json.loads(m['output'][0]['arguments'])['command'] for m in traj['messages']
            if m.get('object')=='response']==commands
    assert all(os.environ['OPENAI_API_KEY'] not in f.read_text() for f in d.rglob('*.json'))
    feedback=[json.loads(m['output']) for m in traj['messages']
              if m.get('type')=='function_call_output' and isinstance(m['output'],str)]
    restored=next(i for i,m in enumerate(feedback) if 'Restored main.py' in m.get('output',''))
    assert not feedback[restored]['turn_budget']['can_submit']
    assert 'BLOCKED' in feedback[restored+1]['output']
    first_workspace=run/'tasks'/task.id/'workspace'
    assert (first_workspace/'last_good_scene.py').read_bytes()==(first_workspace/'main.py').read_bytes()
    assert '# changed' not in (first_workspace/'main.py').read_text()
    # Separate scenario exercises the new tools, preserving the original negative cases.
    commands=scene_commands
    seen.clear()
    second=d/'scene-contract'
    newrun=second/'run'
    newrun.mkdir(parents=True)
    batch.save(second/'tasks.json',[rec])
    g.write_manifest(newrun,cfg,second/'tasks.json',[task],pre)
    with patch.object(model,'describe',side_effect=lambda messages:enhanced()),patch.object(g,'get_model',return_value=model),patch.object(model,'_query',side_effect=query),patch.object(model,'_calculate_cost',return_value={'cost':0.0}):
        result=g.run_task(task,cfg,newrun,g.CallBudget(30))
    td=newrun/'tasks'/task.id
    print('scene result',result['status'],result['exit_status'],result['error'])
    assert result['status']=='accepted' and result['n_blocked']==1 and seen==commands
    batch.save(newrun/'summary.json',dict(all_selected_tasks={'accepted':1}))
    batch.publish(second,task,cfg,0)
    track=batch.read(td/'traj.json')
    feedback=[m['output'] for m in track['messages'] if m.get('type')=='function_call_output']
    assert 'Line offset: +0' in json.loads(feedback[3])['output']
    assert '   16\tblue=vc.create_ceramic' in json.loads(feedback[4])['output']
    assert track['extensions']['tool_versions']['vc_tools_version']=='2.0'
    proof=g.audit(task,cfg,td,track)
    assert proof==track['extensions']['validation']
    assert proof['actions']==proof['turns']+1 and proof['results']==proof['actions']-1
    assert result['n_calls']==len(commands) and result['n_calls_total']==len(commands)+1
    assert result['enhancement']['status']=='success'
    snapshot=td/'enhancement.json'
    saved=snapshot.read_bytes()
    assert proof['enhancement_sha256']==result['enhancement']['snapshot_sha256']
    snapshot.unlink()
    denied(lambda:g.audit(task,cfg,td,track))
    snapshot.write_bytes(saved+b' ')
    denied(lambda:g.audit(task,cfg,td,track))
    snapshot.write_bytes(saved)
    for field in ('snapshot_sha256','model_name','status'):
        denied(lambda:g.audit(task,cfg,td,track,{**result['enhancement'],field:'changed'}))
    changed=deepcopy(track)
    changed['messages'][1]['content'][0]['text']=changed['messages'][1]['content'][0]['text'].replace(
        'Synthetic scene.', 'Other scene.', 1)
    denied(lambda:g.audit(task,cfg,td,changed))
    original_image=img.read_bytes()
    Image.new('RGB',(64,64),'green').save(img)
    denied(lambda:g.audit(task,cfg,td,track))
    img.write_bytes(original_image)
    assert g.audit(task,cfg,td,track)==proof
    assert (td/'workspace/main.py').read_bytes()==(td/'final_run/main.py').read_bytes()
    assert (td/'workspace/last_good_scene.py').read_bytes()==(td/'final_script.py').read_bytes()
    assert 'def vc_' not in (td/'final_script.py').read_text()
    assert 'import vc_tools as vc' in (td/'final_script.py').read_text()
    assert all('scene_tool' not in m.get('extra',{}) for m in track['messages'])
    assert len(track['extensions']['previews'])==3
    first,previous,last=track['extensions']['previews']
    assert not first['ok'] and previous['script_sha256']!=last['script_sha256']
    assert last['vc_tools_sha256']==proof['artifacts']['vc_tools_sha256']==result['execution']['vc_tools_sha256']
    assert track['messages'][1]['content'][0]['text'].count('### Selection guide')==1
    for index in [0,1]:
        changed=deepcopy(track)
        changed['messages'][1]['content'][index]['text']+=' altered'
        denied(lambda:g.audit(task,cfg,td,changed))
    changed=deepcopy(track)
    changed['messages'][1]['content'][2]['image_url']+='x'
    denied(lambda:g.audit(task,cfg,td,changed))
    for key in ('effective_prompt_sha256','instance_sha256','system_sha256'):
        denied(lambda:g.audit(task,cfg,td,track,{**result['enhancement'],key:'tampered'}))
    for key in ('vc_tools_sha256','vc_tools_docs_sha256','enhance_template_sha256'):
        with patch.object(g,'versions',return_value={**cfg['artifacts'],key:'tampered'}):
            denied(lambda:g.audit(task,cfg,td,track))
    changed=deepcopy(track)
    feedback=json.loads(changed['messages'][3]['output'])
    budget=feedback['turn_budget']
    assert budget['limit']==cfg['agent']['step_limit']
    assert budget['remaining_including_next']==budget['limit']-1
    budget['remaining_including_next']-=1
    changed['messages'][3]['output']=json.dumps(feedback)
    denied(lambda:g.audit(task,cfg,td,changed))
    import dataclasses
    wrong=dataclasses.replace(task,prompt='Other prompt')
    denied(lambda:batch.publish(second,wrong,cfg,0))
    print('SCENE_OK',proof['turns'],proof['script_sha256'])
    print('CONTRACT_OK',traj['extensions']['validation']['turns'])
if __name__=='__main__':
    test(Path(sys.argv[1]).resolve())
