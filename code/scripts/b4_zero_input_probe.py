"""B4 前置探针：补零块经 backbone.blocks[0] 后是否仍为零（只加载权重，不读数据）。"""
import json, os, sys, types
import torch, yaml
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ol = torch.load
torch.load = lambda *a, **k: _ol(*a, **{**k, "map_location": "cpu"})
sys.modules.setdefault("pypcd", types.ModuleType("pypcd"))
from opencood.tools import train_utils
MODEL = "/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_valcfg"
hypes = yaml.load(open(os.path.join(MODEL, "config.yaml"), encoding="utf-8"), Loader=yaml.UnsafeLoader)
model = train_utils.create_model(hypes)
_, model = train_utils.load_saved_model(MODEL, model, 16)
model.eval()
bb = None
for name, m in model.named_modules():
    if hasattr(m, "blocks") and hasattr(m, "deblocks"):
        bb = m; bbname = name; break
out = {"backbone": bbname}
with torch.no_grad():
    z = torch.zeros(1, 64, 200, 704)
    y = bb.blocks[0](z)
    inner = y[..., 8:-8, 8:-8]
    out.update(shape=list(y.shape), frac_nonzero=float((inner != 0).float().mean()),
               mean_abs=float(inner.abs().mean()), per_pixel_l2_mean=float(inner.norm(dim=1).mean()),
               channels_nonzero=int((inner.abs().amax(dim=(0, 2, 3)) > 0).sum()))
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open("/mnt/d/shen/PKU/PIJWM/code/artifacts/b4_zero_input_probe.json", "w"), indent=1)
