"""Offline Blender data checks. Never opens any benchmark input."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Video-Coder-RL/uni-agent/examples/video_coder'))
import bpy, _cycles
from mathutils import Vector
from video_coder_harness import vc_tools as vc

def fails(fn,*a,**kw):
    try:
        fn(*a,**kw)
    except (TypeError,ValueError) as exc:
        return str(exc)
    raise AssertionError(fn)

def close(p,q):
    assert (Vector(p)-Vector(q)).length<1e-4,(p,q)

s=bpy.context.scene
assert bpy.app.build_options.cycles and _cycles.with_openimagedenoise
assert Path(sys.prefix)==Path(__file__).resolve().parents[1]/'envs/vcColor'
for fn in vc.__all__:
    if not fn.startswith('create_'): continue
    kind=fn[7:]
    args=dict(colors=['FFFF00','00FF00','0000FF'],stops=[0,.4,1]) if kind=='noise_bump' else {}
    mat=getattr(vc,fn)(**args)
    assert isinstance(mat,bpy.types.Material)
    nodes=mat.node_tree.nodes
    assert next(x for x in nodes if x.type=='OUTPUT_MATERIAL').inputs['Surface'].is_linked
    if kind in ('noise_bump','wood','fabric','stone','liquid'):
        bs=next(x for x in nodes if x.type=='BSDF_PRINCIPLED')
        assert bs.inputs['Normal'].is_linked
        if kind!='liquid': assert bs.inputs['Base Color'].is_linked
        assert len(next(x for x in nodes if x.type=='VECT_MATH').inputs[1].default_value)==3
plain = vc.create_ceramic('F2EFE8', .24, 0, .42, 'Plain', detail=0)
assert len(plain.node_tree.nodes) == 2
for style in ('glazed', 'speckled', 'rustic'):
    ceramic = vc.create_ceramic(style=style, detail=.7, seed=42)
    shader = next(node for node in ceramic.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    assert all(shader.inputs[key].is_linked for key in ('Normal', 'Base Color', 'Roughness'))
    assert any(node.type == 'TEX_VORONOI' for node in ceramic.node_tree.nodes) == (style == 'speckled')
for invalid in (dict(style='unknown'), dict(detail=1.1), dict(seed=True)):
    fails(vc.create_ceramic, **invalid)
from video_coder_harness.vc_tools._validation import STYLES

for factory, styles in STYLES.items():
    create = getattr(vc, factory)
    fails(create, style='unknown')
    fails(create, seed=0.1)
    for style in styles:
        material = create(style=style, seed=42)
        output = next(node for node in material.node_tree.nodes if node.type == 'OUTPUT_MATERIAL')
        assert output.inputs['Surface'].is_linked
        assert output.inputs['Volume'].is_linked == (style == 'cloudy')
for create in (vc.create_glass, vc.create_liquid):
    fails(create, absorption=-1)
    assert any(node.type == 'VOLUME_ABSORPTION' for node in create(absorption=2).node_tree.nodes)
fails(vc.create_glass, detail=1.5)
test_mat=vc.create_principled('#808080')
assert abs(next(n for n in test_mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'].default_value[0]-.21586)<.0001
parent=bpy.data.objects.new('parent',None)
s.collection.objects.link(parent)
profile=[[0,0],[1,0],[1,1],[.9,1],[.9,.1],[0,.1]]
ob=vc.lathe(profile,segments=12,parent=parent,material=mat,location=[1,2,3])
assert ob.parent==parent and ob.data.materials[0]==mat and len(ob.data.vertices)==50
close(ob.location,(1,2,3))
tube=vc.sweep([[0,0,0],[0,0,1],[0,0,1],[.3,0,2]],[.2,.2,.2,.1],segments=12)
rows=[[(0,0,z),(1,0,z),(1,1,z),(0,1,z)] for z in [0,1]]
box=vc.loft(rows)
for obj in [ob,tube,box]:
    import bmesh
    mesh=bmesh.new()
    mesh.from_mesh(obj.data)
    assert all(e.is_manifold for e in mesh.edges) and mesh.calc_volume(signed=True)>0
    assert all(f.calc_area()>0 for f in mesh.faces)
    mesh.free()
fails(vc.loft,[rows[0],rows[1][::-1]])
fails(vc.loft,[rows[0],rows[1][:-1]])
fails(vc.lathe,profile,parent=3)
s.frame_start=1
s.frame_end=8
rest=[p.co.copy() for p in box.data.vertices]
box.shape_key_add(name='Basis')
assert vc.morph_track(box,lambda f:[p+Vector((f,0,0)) for p in rest],step=3)==box
for f in (1,2,4,6,7,8):
    s.frame_set(f)
    evaluated=box.evaluated_get(bpy.context.evaluated_depsgraph_get())
    close(evaluated.data.vertices[0].co,rest[0]+Vector((f,0,0)))
assert 'already' in fails(vc.morph_track,box,lambda f:rest)
assert 'frame 1' in fails(vc.morph_track,tube,lambda f:[(1,2,3)])
clone=ob.copy()
s.collection.objects.link(clone)
fails(vc.morph_track,ob,lambda f:[])
params=dict(location=(0,0,5),rotation=(0,0,0),fov_x=1,aspect=832/480)
close(vc.at_depth([.5,.5],5,camera_params=params),(0,0,0))
fails(vc.on_plane,[.5,.5],[0,0,0],[1,0,0],camera_params=params)
fails(vc.on_plane,[.5,.5],[0,0,6],[0,0,1],camera_params=params)
cam=s.camera
cam.parent=parent
parent.location=(2,1,0)
parent.rotation_euler.z=.3
cam.location=(0,0,5)
cam.rotation_euler=(0,0,0)
for kind in ('PERSP','ORTHO'):
    cam.data.type=kind
    cam.data.shift_x=.14
    points=[]
    for w,h in [(416,240),(832,480)]:
        s.render.resolution_x=w
        s.render.resolution_y=h
        p=vc.at_depth([.2,.8],5,camera=cam)
        points.append(p)
        close(vc.world_to_uv(p,camera=cam),(.2,.8))
        close(vc.on_plane([.2,.8],[0,0,0],[0,0,1],camera=cam),p)
        from bpy_extras.object_utils import world_to_camera_view
        xy=world_to_camera_view(s,cam,p)
        close((xy.x,1-xy.y),(.2,.8))
    close(*points)
    for x,y in [(0,0),(832,480),(-20,510)]:
        pt=vc.pixel_at_depth(x,y,5,832,480,camera=cam,allow_outside=True)
        close(vc.world_to_uv(pt,camera=cam),(x/832,y/480))
    fails(vc.pixel_at_depth,833,0,5,832,480,camera=cam)
    fails(vc.at_depth,(1.01,.2),5,camera=cam)
    fails(vc.on_plane,(1.01,.2),(0,0,0),(0,0,1),camera=cam)
fails(vc.pixel_at_depth,0,0,5,0,480,camera_params=params)
close(vc.pixel_at_depth(416,240,5,832,480,camera_params=params),(0,0,0))

flat=[[(i,j,0) for i in range(3)] for j in range(2)]
grid=vc.grid_surface(flat,material=mat,parent=parent)
surface=vc.parametric_surface(lambda u,v:(u*2,v,0),3,2,reverse=True)
assert len(grid.data.polygons)==2 and len(grid.data.edges)==7
assert grid.data.polygons[0].normal.z>.99 and surface.data.polygons[0].normal.z<-.99
for i,vert in enumerate(surface.data.vertices):
    close(vert.co,flat[i//3][i%3])
raw=vc.mesh(flat[0]+flat[1],[(0,1,4,3),(1,2,5,4)])
for vals in (list(range(6)),list(reversed(range(6)))):
    assert vc.set_attribute(raw,'mask',vals)==raw
    assert [x.value for x in raw.data.attributes['mask'].data]==vals
fails(vc.set_attribute,raw,'position',vals)
fails(vc.set_attribute,raw,'mask',[1])
for face in ([1,2,3],[0,0,1],[0,True,2],[0,1,2]):
    fails(vc.mesh,flat[0],[face])
fails(vc.grid_surface,[flat[0],flat[1][1:]])
fails(vc.parametric_surface,lambda u,v:(u,v,0),2000,2000)
assert 'row 0 column 0' in fails(vc.parametric_surface,lambda u,v:(u,v),2,2)

paths=[[(i,0,0),(i,0,1),(i,.1,2)] for i in range(2)]
sizes=[[.1,.1,.05]]*2
before=len(s.objects)
bundle=vc.sweep_many(paths,sizes,material=mat,parent=parent)
assert len(s.objects)==before+1 and bundle.data.materials[0]==mat and bundle.parent==parent
assert len(bundle.data.vertices)==48 and len(bundle.data.polygons)==36
assert all(len({v//24 for v in face.vertices})==1 for face in bundle.data.polygons)
for i,p in enumerate(paths):
    single=vc.sweep(p,sizes[i],segments=8)
    for j,pt in enumerate(single.data.vertices):
        close(bundle.data.vertices[i*24+j].co,pt.co)
assert 'path 1' in fails(vc.sweep_many,paths,[sizes[0],[.1]])
fails(vc.sweep_many,paths*10,sizes*10,segments=1)
fails(vc.sweep_many,paths*100,sizes*100,segments=512)

s.frame_set(3)
assert vc.keyframe_track(grid,'location',[(1,(0,0,0)),(8,(7,0,0))])==grid
assert s.frame_current==3
close(grid.location,(2,0,0))
vc.keyframe_track(grid,'scale',[(1,(1,1,1)),(8,(2,2,2))],'CONSTANT')
vc.keyframe_track(grid,'rotation_euler',[(1,(0,0,0)),(8,(0,0,1))],'BEZIER')
for curve in grid.animation_data.action.fcurves:
    desired={'location':'LINEAR','scale':'CONSTANT','rotation_euler':'BEZIER'}[curve.data_path]
    assert all(k.interpolation==desired for k in curve.keyframe_points)
for prop in ('location','name'):
    fails(vc.keyframe_track,grid,prop,[(1,(0,0,0)),(8,(7,0,0))])
fails(vc.keyframe_track,raw,'scale',[(3,(1,1,1)),(2,(2,2,2))])
raw.driver_add('location',0)
fails(vc.keyframe_track,raw,'location',[(1,(0,0,0)),(8,(1,0,0))])

calls=[]
def moving_rows(f):
    calls.append(f)
    return [[(x+f,y,z) for x,y,z in row] for row in rows]
lofted=vc.loft_track(moving_rows,step=3)
assert calls==[1,4,7,8]
def path(f):
    return [(0,0,0),(.01*f,.04,1),(.1*f,.12,2)]
seen=[]
def widths(f):
    seen.append(f)
    return [.1,.12,.02*f]
moving=vc.sweep_track(path,widths,segments=8,step=3)
assert seen==[1,4,7,8]
last=None
for f in seen:
    s.frame_set(f)
    dg=bpy.context.evaluated_depsgraph_get()
    close(lofted.evaluated_get(dg).data.vertices[0].co,(f,0,0))
    vs=moving.evaluated_get(dg).data.vertices
    close(sum((v.co for v in vs[16:]),Vector((0,0,0)))/8,path(f)[-1])
    assert abs((vs[16].co-Vector(path(f)[-1])).length-.02*f)<1e-4
    axis=vs[0].co.normalized()
    if last is not None:assert axis.dot(last)>.95
    last=axis
before=len(s.objects)
msg=fails(vc.sweep_track,lambda f:path(f) if f==1 else [(0,0,0)]*3,[.1]*3)
assert 'vc.sweep_track | frame 3' in msg,msg
msg=fails(vc.loft_track,lambda f:rows if f==1 else [row[:3] for row in rows])
assert 'vc.loft_track | frame 3' in msg,msg
msg=fails(vc.loft_track,lambda f:rows if f==1 else [rows[0],rows[0]])
assert 'frame 3' in msg and 'ring 1' in msg,msg
fails(vc.sweep_track,lambda f:[(0,0,0),(0,0,1),(0,0,0)],[.1]*3)
assert len(s.objects)==before
s.frame_end=1000
fails(vc.loft_track,lambda f:rows,step=1)
fails(vc.sweep_track,lambda f:[(0,0,i) for i in range(1000)],[.1]*1000,step=2)
assert len(s.objects)==before
print('BLENDER_TOOLS_OK',bpy.app.version_string,len(vc.__all__))
