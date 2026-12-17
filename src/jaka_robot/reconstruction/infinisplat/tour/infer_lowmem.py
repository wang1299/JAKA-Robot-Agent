"""One pose-mode block on a shared GPU, using the pinned upstream inference script."""
from pathlib import Path
import sys,torch
v3=Path.cwd()/'InfiniSplat/InfiniSplat_v3'
sys.path.insert(0,str(v3))
source=v3/'inference.py'
script=source.read_text()
def change(before,after):
    global script
    if script.count(before)!=1: raise RuntimeError(before)
    script=script.replace(before,after)
def offload(module,device):
    module.to(device).eval().requires_grad_(False)
    module.visual_geometry_transformer.register_forward_hook(lambda m,a,r: m.cpu() and None)
    if hasattr(module,'depth_head'):
        from functools import partial
        module.depth_head.forward=partial(module.depth_head.forward,frames_chunk_size=1)
    else:
        module.gs_renderer.decoder.decode_chunk_size=1
    for name,child in module.named_modules():
        if name.endswith(('frame_blocks','global_blocks')):
            for block in child:
                block.to('cpu')
                block.register_forward_pre_hook(lambda m,a: m.to(device) and None)
                block.register_forward_hook(lambda m,a,r: m.to('cpu') and None)
    torch.cuda.empty_cache()
change('model.to(device).eval().requires_grad_(False)','model.eval().requires_grad_(False)')
change('teacher.to(device).eval().requires_grad_(False)','offload(teacher,device)')
change('    export_points(preds, outdir)', '    # The tour only requires Gaussian primitives.')
change("        preds = model(views, geometry, cond_flags=cond_flags)", """        print('[Geometry peak MiB]', torch.cuda.max_memory_allocated()//1048576)
        del teacher
        torch.cuda.empty_cache()
        offload(model,device)
        preds = model(views, geometry, cond_flags=cond_flags)
        print('[Combined peak MiB]',torch.cuda.max_memory_allocated()//1048576, torch.cuda.max_memory_reserved()//1048576)
        del model
        torch.cuda.empty_cache()""")
free,total=torch.cuda.mem_get_info()
print('Free MiB',free//1048576)
if free<6550*1048576:raise RuntimeError('GPU busy, retry later')
torch.cuda.set_per_process_memory_fraction((free-1400*1048576)/total)
exec(compile(script,str(source),'exec'),dict(__file__=str(source),__name__="__main__",offload=offload))
