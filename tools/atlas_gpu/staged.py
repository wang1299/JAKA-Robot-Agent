"""Run pinned InfiniSplat_v3 with the two frozen networks moved to CUDA in turn."""
from pathlib import Path
import sys
import torch
v3=Path(__file__).resolve().parent/'InfiniSplat/InfiniSplat_v3'
sys.path.insert(0,str(v3))
source=v3/'inference.py'
script=source.read_text()
def change(before,after):
    global script
    if script.count(before)!=1:
        raise RuntimeError('Unexpected inference.py revision, check InfiniSplat version')
    script=script.replace(before,after)
change("model.to(device).eval().requires_grad_(False)","model.eval().requires_grad_(False)")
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
exec(compile(script,str(source),'exec'),dict(__file__=str(source),__name__="__main__"))
