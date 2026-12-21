"""Run pinned InfiniSplat_v3 with the two frozen networks moved to CUDA in turn."""
from pathlib import Path
import sys
import torch
v3=Path.cwd()/'InfiniSplat/InfiniSplat_v3'
sys.path.insert(0,str(v3))
source=v3/'inference.py'
script=source.read_text()
def change(before,after):
    global script
    if script.count(before)!=1:
        raise RuntimeError('Unexpected inference.py revision, check InfiniSplat version')
    script=script.replace(before,after)
change("model.to(device).eval().requires_grad_(False)","model.eval().requires_grad_(False)")
if '--native-rgbd' in sys.argv:
    # This adapter is deliberately opt-in. Other v3 jobs use upstream preprocessing.
    import numpy as np
    from src.utils import scene_io
    sys.argv.remove('--native-rgbd')
    ix=sys.argv.index('--resolution')+1
    if sys.argv[ix:ix+2]!=['1280','800'] or '--no_depth_rgb' not in sys.argv:
        raise ValueError('Expected 1280x800 RGB-D walk without padded image exports')
    sys.argv[ix:ix+2]=['1288','812']

    def native_view(image,K,resolution_wh,depthmap=None):
        if image.size!=(1280,800) or tuple(resolution_wh)!=(1288,812) or K is None or depthmap is not None:
            raise ValueError('RGB-D image or calibration mismatch')
        pixels=np.asarray(image.convert('RGB'))
        padded=np.pad(pixels,((6,6),(4,4),(0,0)),mode='edge')
        intrinsics=K.astype(np.float32).copy()
        intrinsics[:2,2]+=[4,6]
        return torch.from_numpy(padded.transpose(2,0,1).copy()).float()/255,torch.from_numpy(intrinsics)

    scene_io.preprocess_view=native_view
    # Reuse the renderer's exclusion mask only at splat decoding, after geometry
    # inference. Never pass synthetic depth to the pose-conditioned encoders.
    def exclude_border(module,args):
        views,geometry,features=args
        b,s,_,h,w=views['img'].shape
        mask=views['img'].new_full((b,s,h,w),-1.)
        mask[:,:,6:-6,4:-4]=0
        return dict(views,depthmap=mask),geometry,features
    change("    teacher = GeometryWorldMirror", """    model.gs_renderer.filter_sky_infer=True
    model.gs_renderer.register_forward_pre_hook(exclude_border)
    model.gs_renderer.decoder.decode_chunk_size=1
    print('[Native RGB-D] 1280x800, padding=(4,6), border excluded')
    teacher = GeometryWorldMirror""")
    change("    load_model_weights(model,", """    from functools import partial
    teacher.depth_head.forward=partial(teacher.depth_head.forward,frames_chunk_size=1)
    load_model_weights(model,""")
    # The workbench derives its point cloud from measured depth separately.
    change('    export_points(preds, outdir)','    # no duplicate point cloud')
change("        preds = model(views, geometry, cond_flags=cond_flags)", """        print('[Geometry peak MiB]', torch.cuda.max_memory_allocated()//1048576)
        del teacher
        torch.cuda.empty_cache()
        model.to(device)
        preds = model(views, geometry, cond_flags=cond_flags)
        print('[Combined peak MiB]',torch.cuda.max_memory_allocated()//1048576, torch.cuda.max_memory_reserved()//1048576)
        del model
        torch.cuda.empty_cache()""")
free,total=torch.cuda.mem_get_info()
print('Free MiB',free//1048576)
torch.cuda.set_per_process_memory_fraction(max(.01,(free-1250*1048576)/total))
exec(compile(script,str(source),'exec'),dict(__file__=str(source),__name__="__main__",
                                            exclude_border=globals().get('exclude_border')))
