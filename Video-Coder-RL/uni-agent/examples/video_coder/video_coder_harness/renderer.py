"""Render trusted fixed profiles over the submitted scene."""
import os
from pathlib import Path
import time
def setup(s,h,mode):
    short=mode=='preflight'
    preview=mode=='preview'
    c=s.cycles
    r=s.render
    s.frame_start=1
    s.frame_end=4 if short else h['frame_count']
    s.frame_step=1
    r.fps=h['fps']
    r.fps_base=1.0
    r.engine='CYCLES'
    c.device=h.get('render_device','CPU')
    c.samples=1 if short else h[mode+'_samples']
    c.max_bounces=h['max_bounces']
    c.use_adaptive_sampling=False
    c.seed=17
    c.use_animated_seed=False
    c.use_denoising=False if short else h['oidn']
    c.denoiser='OPENIMAGEDENOISE'
    c.denoising_use_gpu=False
    c.denoising_input_passes='RGB_ALBEDO_NORMAL'
    for layer in s.view_layers: layer.cycles.use_denoising=True
    w,y=h['resolution']
    if short: w,y=104,60
    if preview:
        y=round(h['preview_width']*y/w)
        w=h['preview_width']
    r.resolution_x=w
    r.resolution_y=y
    r.resolution_percentage=100
    r.pixel_aspect_x=r.pixel_aspect_y=1.0
    r.threads_mode='FIXED'
    r.threads=h['threads']
    r.use_border=False
    r.film_transparent=False
    r.use_compositing=False
    r.use_sequencer=False
    s.view_settings.view_transform='AgX'
    r.image_settings.file_format='JPEG' if preview else 'FFMPEG'
    if preview:
        r.image_settings.quality=95
    else:
        r.ffmpeg.format='MPEG4'
        r.ffmpeg.codec='H264'
        r.ffmpeg.constant_rate_factor='HIGH'
    return settings(s)
def settings(s):
    r=s.render
    c=s.cycles
    return dict(engine=r.engine,device=c.device,spp=c.samples,bounces=c.max_bounces,seed=c.seed,
                oidn=c.use_denoising,denoiser=c.denoiser,denoising_gpu=c.denoising_use_gpu,
                frames=[s.frame_start,s.frame_end],step=s.frame_step,threads=r.threads,
                resolution=[r.resolution_x,r.resolution_y],fps=r.fps/r.fps_base,format=r.image_settings.file_format)
def render(bpy,s,h,mode,dest,expected,*,mark=None):
    if bpy.context.scene!=s or not s.camera: raise ValueError('Active scene must have a camera')
    if settings(s)!=expected: raise ValueError('Do not override the harness rendering settings')
    actual=setup(s,h,mode)
    if actual!=expected or actual['device']!=(h.get('render_device','CPU')) or actual['engine']!='CYCLES': raise RuntimeError('invalid profile')
    dest=Path(dest)
    start=time.monotonic()
    def begin(scene, *_):
        if mark: mark('frame_start', frame=scene.frame_current)
    def end(scene, *_):
        if mark: mark('frame_done', frame=scene.frame_current)
    handlers=bpy.app.handlers
    handlers.render_pre.append(begin)
    handlers.render_post.append(end)
    try:
        frames=_write_frames(bpy,s,h,mode,dest)
    finally:
        handlers.render_pre.remove(begin)
        handlers.render_post.remove(end)
    if settings(s)!=actual: raise RuntimeError('renderer settings changed')
    return dict(settings=actual,preview_frames=frames,render_seconds=round(time.monotonic()-start,3))


def _write_frames(bpy,s,h,mode,dest):
    frames=[]
    if mode=='preview':
        count=h['preview_frames']
        frames=[1+round(i*(s.frame_end-1)/(count-1)) for i in range(count)]
        for i in range(1,s.frame_end+1):
            s.frame_set(i)
            if i not in frames: continue
            s.render.filepath=str(dest/f'frame-{i:03}.jpg')
            if 'FINISHED' not in bpy.ops.render.render(write_still=True): raise RuntimeError('preview failed')
    else:
        s.frame_set(1)
        s.render.filepath=str(dest/h['output_video'])
        if 'FINISHED' not in bpy.ops.render.render(animation=True): raise RuntimeError('render failed')
    return frames
