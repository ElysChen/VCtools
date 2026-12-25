"""Cycles runner under the project-only bpy interpreter."""
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path


def summarize(bpy, samples: int) -> dict:
    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    objects = list(scene.objects)
    by_type: dict[str, int] = {}
    for o in objects:
        by_type[o.type] = by_type.get(o.type, 0) + 1
    animated = sorted(o.name for o in objects if o.animation_data and o.animation_data.action)
    start, end = scene.frame_start, scene.frame_end
    frames = sorted({start, end, *[round(start + i * (end - start) / (samples - 1)) for i in range(samples)]})

    meshes = [o for o in objects if o.type == "MESH"]
    positions: dict[str, list] = {}
    out_of_view: dict[str, list[int]] = {}
    n_faces = 0
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for f in frames:
        scene.frame_set(f)
        for o in meshes:
            loc = o.matrix_world.translation
            if o.name in animated or (o.parent and o.parent.name in animated):
                positions.setdefault(o.name, []).append([f, *[round(v, 3) for v in loc]])
            if scene.camera:
                p = world_to_camera_view(scene, scene.camera, loc)
                if not (0 <= p.x <= 1 and 0 <= p.y <= 1 and p.z > 0):
                    out_of_view.setdefault(o.name, []).append(f)
    for o in meshes:
        n_faces += len(o.evaluated_get(depsgraph).data.polygons)
    return {
        "blender": bpy.app.version_string,
        "frame_range": [start, end],
        "fps": scene.render.fps,
        "camera": scene.camera.name if scene.camera else None,
        "n_objects": len(objects),
        "objects_by_type": by_type,
        "n_faces_evaluated": n_faces,
        "animated_objects": animated,
        "sampled_frames": frames,
        "moving_mesh_positions": positions,
        "mesh_origins_out_of_camera_view": out_of_view,
    }


def install_guards(bpy) -> None:
    """Turn the most common hard crash into a Python error with a line number.

    Mesh.from_pydata does not check indices: an edge or face that references a vertex that does not exist
    corrupts Blender's memory and kills the process (SIGABRT/SIGSEGV) with no traceback.
    """
    original = bpy.types.Mesh.from_pydata

    def checked_from_pydata(self, vertices, edges, faces, *args, **kwargs):
        n = len(vertices)
        for kind, items, min_len in (("edge", edges, 2), ("face", faces, 3)):
            for i, item in enumerate(items):
                idx = list(item)
                if len(idx) < min_len:
                    raise ValueError(f"from_pydata: {kind} {i} has {len(idx)} vertices, needs at least {min_len}")
                bad = [v for v in idx if not (isinstance(v, int) and 0 <= v < n)]
                if bad:
                    raise ValueError(f"from_pydata: {kind} {i} uses vertex index {bad[0]!r}, "
                                     f"but the mesh has only {n} vertices (valid indices 0..{n - 1})")
                if len(set(idx)) != len(idx):
                    raise ValueError(f"from_pydata: {kind} {i} repeats a vertex: {tuple(idx)}")
        return original(self, vertices, edges, faces, *args, **kwargs)

    bpy.types.Mesh.from_pydata = checked_from_pydata


def verify_library(vc, expected):
    from artifact_versions import LIBRARY, library_digest
    if library_digest()!=expected or Path(vc.__file__).resolve()!=LIBRARY/'__init__.py':
        raise ValueError('Project vc_tools version or location changed')
    for name, module in tuple(sys.modules.items()):
        if name.startswith('vc_tools.') and Path(module.__file__).resolve().parent != LIBRARY:
            raise ValueError('Unexpected vc_tools module location')


def main():
    import resource
    from pathlib import Path
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here))
    from renderer import setup, render
    script,dest,result_path=map(lambda p:Path(p).resolve(),sys.argv[1:4])
    mode=sys.argv[4]
    h=json.loads(sys.argv[5])
    start=time.monotonic()
    result={'ok':False}
    def mark(stage, **fields):
        event = dict(stage=stage, elapsed=round(time.monotonic()-start, 5), **fields)
        print("VC_STAGE " + json.dumps(event), flush=True)
    mark("process_start", pid=os.getpid(), cuda_cache=os.environ.get("CUDA_CACHE_PATH"))
    try:
        cpus=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,cpus[:h['threads']])
        mark("import_bpy")
        import bpy
        mark("init_scene")
        import vc_tools
        verify_library(vc_tools, h["vc_tools_sha256"])
        bpy.ops.wm.read_factory_settings(use_empty=False)
        install_guards(bpy)
        s=bpy.context.scene
        profile=setup(s,h,mode)
        result['init_seconds']=round(time.monotonic()-start,4)
        mark("build_scene")
        built=time.monotonic()
        runpy.run_path(str(script),run_name='__main__')
        result['build_seconds']=round(time.monotonic()-built,4)
        if h.get('render_device') == 'GPU':
            from gpu_render import cuda
            from renderer import settings
            if settings(s) != profile:
                raise ValueError('Do not override the harness rendering settings')
            try:
                mark("select_cuda")
                result['gpu'] = cuda(bpy)
                mark("cuda_selected", name=result['gpu']['name'])
            except (ImportError, RuntimeError, TypeError, ValueError, AttributeError, KeyError, OSError) as exc:
                result['gpu_fallback'] = 'GPU_FALLBACK: ' + str(exc)[:300] + ' -> CPU'
                mark('cpu_fallback', reason=result['gpu_fallback'])
                h = dict(h, render_device='CPU')
                profile = setup(s,h,mode)
        mark("render_start", device=profile["device"])
        result.update(render(bpy,s,h,mode,dest,profile,mark=mark))
        mark("render_done")
        scene=summarize(bpy,h['summary_samples'])
        scene['materials']=[m.name for m in bpy.data.materials if m.users][:32]
        scene['lights']=[o.name for o in s.objects if o.type=='LIGHT'][:16]
        scene['camera_motion']=bool(s.camera.animation_data)
        verify_library(vc_tools,h['vc_tools_sha256'])
        result.update(ok=True,scene=scene,vc_tools_sha256=h['vc_tools_sha256'])
    except BaseException as exc:
        stack = traceback.extract_tb(exc.__traceback__)
        lines = [f.lineno for f in stack if f.filename==str(script)]
        if isinstance(exc,(ValueError,TypeError)) and str(exc).startswith('vc.'):
            line = f'main.py:{lines[-1]} | ' if lines else ''
            result['error_summary'] = (line + str(exc))[:300]
        result['traceback']=traceback.format_exc(limit=8).replace(str(script.parent)+'/', '')
    result['cpu_seconds']=time.process_time()
    result['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mark("complete", ok=result["ok"])
    result_path.write_text(json.dumps(result))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result['ok'] else 1)

if __name__=='__main__': main()
