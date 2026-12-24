"""Offline scene tool contract checks. No API or Blender process."""
import ast

import os
from pathlib import Path
import inspect
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
V=ROOT/'Video-Coder-RL/uni-agent/examples/video_coder'
sys.path.insert(0,str(V))
from video_coder_harness import tasks, generate as g
from video_coder_harness.agent import GuardedAgent,LimitsExceeded
from video_coder_harness.execution_policy import allowed_command
from video_coder_harness import vc_tools as vc
from video_coder_harness.vc_tools._validation import field,LIMITS
from video_coder_harness.static_check import check_source
from video_coder_harness.artifact_versions import document,library_digest


class Tests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d=Path(temp.name)
        self.p=self.d/'main.py'
        self.p.write_text("import bpy\nimport vc_tools as vc\ns=bpy.context.scene\ns.camera=None\n")
        self.cfg=g.load_config(V/'configs/teacher.yaml',[V/'configs/gpt_local.yaml'])

    def test_doc(self):
        doc=document('vc_tools.md')
        table=doc.split('### Signatures')[0]
        self.assertEqual(len(vc.__all__),26)
        self.assertEqual(set(re.findall(r'vc\.(\w+)',table)),set(vc.__all__))
        for name in vc.__all__:
            sig=re.search(r'^vc\.('+name+r'\(.*\))$',doc,re.M).group(1)
            fn=ast.parse('def '+sig+': pass').body[0].args
            real=inspect.signature(getattr(vc,name))
            self.assertEqual([a.arg for a in fn.args],list(real.parameters))
            self.assertEqual([ast.literal_eval(v) for v in fn.defaults],
                [p.default for p in real.parameters.values() if p.default is not inspect.Parameter.empty])
        self.assertEqual(set(vc.__all__),{n for n in vc.__all__ if callable(getattr(vc,n))})

    def test_reconstruction_documentation(self):
        full = g.template_vars(self.cfg)['vc_tools_documentation']
        stage = dict(self.cfg, harness=dict(self.cfg['harness'], reconstruction=True))
        static = g.template_vars(stage)['vc_tools_documentation']
        for name in vc.__all__:
            self.assertRegex(full, r'vc\.' + name + r'\b')
            if name.endswith('_track'):
                self.assertIn('vc.' + name + '(', full)
            self.assertEqual(bool(re.search(r'vc\.' + name + r'\b', static)), not name.endswith('_track'))
        self.assertEqual(len(re.findall(r'^vc\.\w+\(', static, re.M)), 8)
        self.assertEqual(len(re.findall(r'^vc\.\w+\(', full, re.M)), 12)
        self.assertNotIn('```python', full)
        self.assertIn('vc.lathe(', static)
        self.assertNotIn('vc.grid_surface(', static)
        self.assertNotIn('_track', static)
        self.assertNotIn('```python', static)
        self.assertNotIn('80-frame shot', static)
        self.assertNotIn('animation-only', full + static)

    def test_reconstruction_feedback(self):
        from video_coder_harness.first_frame import feedback
        from video_coder_harness.models import image_data_url
        reference = self.d / 'reference.png'
        preview = self.d / 'frame-001.jpg'
        Image.new('RGB', (8, 8), 'white').save(reference)
        Image.new('RGB', (4, 4), 'black').save(preview)
        detail = {'ok': True}
        result = feedback(reference, self.d, 'OK<MSWEA_MULTIMODAL_CONTENT>old', detail)
        self.assertEqual(result.count('<MSWEA_MULTIMODAL_CONTENT>'), 2)
        self.assertLess(result.index(image_data_url(reference)), result.index(image_data_url(preview)))
        self.assertNotRegex(result.lower(), 'difference|mse')
        self.assertEqual(detail['mse'], 1.0)
        self.assertTrue((self.d / 'difference.png').is_file())
        with Image.open(self.d / 'comparison.png') as comparison:
            self.assertEqual(comparison.size, (12, 4))

    def test_restricted_edits(self):
        self.p.write_text('verts=[1]; verts=[2]\nscale=40\n')
        for expression in [r's/verts=\[/vertices=[/g', '2s/40/20/', '1iimport math', '3ax = 1', '4cx = 2', '1d']:
            allowed_command(f"sed -i '{expression}' main.py", self.d, {}, 1)
        expected = 'vertices=[1]; vertices=[2]\nscale=20\nx = 2\n'
        self.assertEqual(self.p.read_text(), expected)
        for bad in ['1,2afoo', '0ibar', 's/missing/text/', '1s/x/y/e', '1d;2d']:
            with self.assertRaises(ValueError):
                allowed_command(f"sed -i '{bad}' main.py", self.d, {}, 1)
        self.assertEqual(self.p.read_text(), expected)

    def test_vc_help(self):
        self.p.unlink()
        harness = dict(reconstruction=True)
        code, text, _ = allowed_command('vc_help lathe grid_surface', self.d, harness, 1)
        self.assertEqual(code, 0)
        self.assertIn('vc.lathe(profile_rz', text)
        self.assertIn('vc.grid_surface(rows', text)
        self.assertNotIn('vc.create_wood', text)
        examples = re.findall(r'```python\n(.*?)```', text, re.S)
        self.assertEqual(len(examples), 2)
        for name, example in zip(('lathe', 'grid_surface'), examples):
            self.assertIn('# ', example)
            self.assertIn('vc.' + name + '(', example)
            ast.parse(example)
        self.assertFalse(self.p.exists())
        for command in ('vc_help', 'vc_help morph_track', 'vc_help unknown', 'vc_help ../main.py',
                        'vc_help lathe; ls', 'vc_help' + ' lathe' * 7):
            with self.assertRaises(ValueError):
                allowed_command(command, self.d, harness, 1)
        names = ['keyframe_track', 'morph_track', 'loft_track', 'sweep_track', 'lathe']
        code, text, _ = allowed_command('vc_help ' + ' '.join(names), self.d, {}, 1)
        self.assertEqual(code, 0)
        examples = re.findall(r'```python\n(.*?)```', text, re.S)
        self.assertEqual(len(examples), len(names))
        for name, example in zip(names, examples):
            self.assertIn('vc.' + name + '(', example)
            ast.parse(example)
        self.assertFalse(self.p.exists())

    def test_interpolation(self):
        k=[(1,1),(4,7),(8,15)]
        for mode in ("LINEAR","STEP","SMOOTHSTEP","CATMULL_ROM"):
            for x,y in ((-1,1),(4,7),(9,15)):
                self.assertEqual(vc.interpolate(k,x,mode),y)
        self.assertEqual(vc.interpolate(k,3,"STEP"),1)
        self.assertAlmostEqual(vc.interpolate(k,5,"SMOOTHSTEP"),8.25)
        self.assertAlmostEqual(vc.interpolate(k,6,"CATMULL_ROM"),11)
        self.assertEqual(vc.interpolate([(1,(1,2)),(5,(5,6))],3),(3,4))
        for bad in ([],[(0,1)],[(1,1),(1,2)],[(0,(1,2)),(1,(1,))],[(0,True),(1,2)],[(0,1),(1,float("nan"))]):
            with self.assertRaisesRegex(ValueError,"vc.interpolate"):
                vc.interpolate(bad,0)
        with self.assertRaises(ValueError):vc.interpolate(k,float("inf"))
        with self.assertRaises(ValueError):vc.interpolate(k,2,"INVALID")

    def test_animation_markers(self):
        src=self.p.read_text()
        for code in ("vc.keyframe_track(target,'scale',keys)", "vc.sweep_track(fn,radii)", "vc.loft_track(fn)"):
            result=check_source(src+code)
            self.assertTrue(result["ok"], result)
            self.assertFalse(result["warnings"])
        self.assertTrue(check_source(src+"vc.interpolate(keys,2)")["warnings"])
        self.assertFalse(check_source(src+"vc.mesh(vertices)")["ok"])

    def test_validation(self):
        for k,(lo,hi) in LIMITS.items():
            field(k,lo)
            field(k,hi)
            for value in (True,lo-1,hi+1,float('nan'),float('inf'),'x'):
                with self.assertRaises(ValueError):field(k,value)
        for k in ('step','segments','frame_start','frame_end'):
            with self.assertRaises(ValueError):field(k,4.5)
        for k,v in [('colors',['123456']),('color','bad'),('stops',[.5,.5]),('name','a/b'),
                    ('stretch',[1,0,1]),('smooth',1),('caps',1),('plane_normal',[0]*3),
                    ('uv',[2,0]),('rings',[[[0,0,0]]]),('interpolation','BEZIER'),
                    ('camera_params',{}),('profile_rz',[(0,1),(0,2)]),('radii',[1,0]),
                    ('path',[(0,1,1)]*2),('vertex_function','fn')]:
            with self.assertRaises(ValueError):field(k,v)
        with self.assertRaisesRegex(ValueError,'vc.create_wood.*roughness'):vc.create_wood(roughness=2)
        with self.assertRaisesRegex(ValueError,'stops'):vc.create_stone(stops=[0,.5,1])
        with self.assertRaisesRegex(TypeError,'vc.lathe'):vc.lathe()
        with self.assertRaises(ValueError):vc.lathe([(1,z) for z in range(500)],segments=512)
        with self.assertRaises(ValueError):vc.sweep([(0,0,0),(1,0,0)],[1,2,3])

    def test_access(self):
        src=self.p.read_text()
        for bad in ['vc.lathe()', 'vc._vec(x)', 'vc=1', 'vc.sweep=2', 'import vc_tools',
                    'from vc_tools import *','from vc_tools import lathe','import vc_tools.geometry',
                    'import sys','vc.create_glass(foo=1)', 'def f(vc): pass','import math as vc']:
            self.assertFalse(check_source(src+bad)['ok'],bad)
        self.assertTrue(check_source(src+'vc.create_wood(**params)')['ok'])
        self.assertFalse(check_source(src+'vc.morph_track(obj,fn)')['warnings'])
        for cmd in ['geometry','camera_layout','morph_track','create_materials','vc_tools']:
            with self.assertRaises(ValueError):allowed_command(cmd+' main.py {}',self.d,{},10)
        self.assertEqual(self.p.read_text(),src)
        for link in (os.link,os.symlink):
            self.p.unlink()
            orig=self.d/'other'
            orig.write_text(src)
            link(orig,self.p)
            with self.assertRaises(ValueError):allowed_command('cat main.py',self.d,{},10)
            self.p.unlink()
            self.p.write_text(src)

    def test_paths(self):
        self.assertEqual(g.REPO_ROOT,ROOT)
        self.assertEqual(Path(sys.prefix),ROOT/'envs/vcColor')
        self.assertEqual(self.cfg['harness']['bpy_python'],str(ROOT/'envs/bpy-python'))
        folder=self.d/'samples'
        (folder/'01').mkdir(parents=True)
        (folder/'01/prompt.txt').write_text('Test')
        Image.new('RGB',(10,10),'blue').save(folder/'01/first_frame.png')
        with patch.dict(os.environ,VC_OPENVID_ROOT=str(folder.relative_to(ROOT))):
            rec=tasks.benchmark_record('01')
            tasks.validate_record(rec)
            out=subprocess.check_output([sys.executable,'-B','-c','from video_coder_harness.tasks import benchmark_root; print(benchmark_root())'],cwd=self.d,text=True)
            self.assertEqual(out.strip(),str(folder))
        with patch.dict(os.environ,VC_OPENVID_ROOT='missing'):
            self.assertEqual(tasks.benchmark_root(folder),folder)
            with self.assertRaises(ValueError):tasks.benchmark_root()
        with patch.object(tasks,'REPO_ROOT',self.d/'project'),patch.dict(os.environ,VC_OPENVID_ROOT=''):
            (self.d/'openvid_samples').mkdir()
            with self.assertRaises(ValueError): tasks.benchmark_root()
            local=self.d/'project'/'openvid_samples'
            local.mkdir(parents=True)
            self.assertEqual(tasks.benchmark_root(),local)
        lib=self.d/'lib'
        lib.mkdir()
        q=lib/'example.py'
        q.write_text('x=1')
        with patch('video_coder_harness.artifact_versions.LIBRARY',lib):
            old=library_digest()
            q.write_text('x=2')
            self.assertNotEqual(library_digest(),old)
            (lib/'bad.py').symlink_to(q)
            with self.assertRaises(ValueError):library_digest()
        self.assertEqual(self.cfg['agent']['step_limit'],100)
        self.assertEqual(self.cfg['agent']['wall_time_limit_seconds'],10800)

    def make_agent(self):
        from types import SimpleNamespace
        class Fake:
            def query(self,*a,**k):return dict(object='response',extra={})
            def format_observation_messages(self,*a):return []
            def get_template_vars(self):return {}
        env=SimpleNamespace(config=SimpleNamespace(env={'VCSFT_HARNESS':'{}'},timeout=30),get_template_vars=lambda: {})
        return GuardedAgent(g.BudgetedModel(Fake(),g.CallBudget(150)),env,
                            workdir=str(self.d),**self.cfg['agent'])

    def test_limits(self):
        agent=self.make_agent()
        for i in range(100):
            agent.query()
            if i==60:self.assertEqual(agent.n_calls,61)
        with self.assertRaises(LimitsExceeded):agent.query()
        self.assertEqual(agent.model.requests,100)

    def test_repeats(self):
        agent=self.make_agent()
        msg=dict(extra={'actions':[{'command':'cat main.py'}]})
        for _ in range(5):
            agent.execute_actions(msg)
        with self.assertRaises(LimitsExceeded):
            agent.execute_actions(msg)
