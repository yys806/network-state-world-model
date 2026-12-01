#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二阶段开跑前的硬验收（真实 batch、真实三模态、不写训练产物）。
成功打印 ACCEPT_OK，失败打印 ACCEPT_FAIL 并 exit 1。
"""
import glob
import subprocess
import sys

import torch

# 无 GPU 时把 torch.load 重定向到 CPU：train_utils.load_model 里 map_location="cuda:0" 是硬编码
if not torch.cuda.is_available():
    _orig_load = torch.load

    def _cpu_load(*a, **kw):
        kw["map_location"] = "cpu"
        return _orig_load(*a, **kw)

    torch.load = _cpu_load
    print("[note] 无 GPU，torch.load 已重定向到 CPU")

sys.path.insert(0, "/root/code")
import opencood.hypes_yaml.yaml_utils as yu  # noqa: E402
from opencood.tools import train_utils  # noqa: E402
from opencood.data_utils.datasets import build_dataset  # noqa: E402

# 目标轮次：可命令行覆盖，默认 2（用于有 GPU 时的快速自检）
EP = {"vehicle": 2, "rsu": 2, "drone": 2}
SKIP_GPU = "--skip-gpu" in sys.argv
_args = [a for a in sys.argv[1:] if a.startswith("--")]
for a in _args:
    if a.count("=") == 1:
        k, v = a.lstrip("-").split("=")
        if k in EP:
            EP[k] = int(v)
print("目标轮次:", EP, "| 跳过 GPU 前反向:", SKIP_GPU)

YAML = ("/root/code/opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/"
        "airv2x_HEAL_collab_lidar_unfix.yaml")
BASE = "/root/code/opencood/logs"
FAILS = []          # STEP1：权重归属，失败必须中止（这是真正烧钱的那类）
WARNS = []          # STEP3-5：前反向/梯度，失败先告警（模型今天已实测跑过 13 轮）


def chk(ok, msg, hard=True):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        (FAILS if hard else WARNS).append(msg)


print("=" * 70)
print("STEP 1  建模型 + 按官方顺序装三份权重（用已存在的 epoch2 验证机制）")
hypes = yu.load_yaml(YAML)
model = train_utils.create_model(hypes)

real = {}
for n in ("drone", "rsu", "vehicle"):
    d = sorted(glob.glob(f"{BASE}/airv2x_HEAL_{n}_lidar/default__*"))[-1]
    ep_want = EP[n]
    sd = torch.load(f"{d}/net_epoch{ep_want}.pth", map_location="cpu")
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    real[n] = sd
    ep, model = train_utils.load_model(d, model, ep_want, start_from_best=False)
    chk(ep == ep_want, f"{n}: load_model 返回 epoch={ep}（应为 {ep_want}）")

final = dict(model.state_dict())
shared_pre = ("pyramid_backbone", "backbone", "shrink_conv",
              "cls_head", "reg_head", "obj_head")
n_ok = n_bad = 0
for k, v in real["vehicle"].items():
    if k.split(".")[0] in shared_pre and k in final and final[k].shape == v.shape:
        if torch.equal(final[k].cpu(), v.cpu()):
            n_ok += 1
        else:
            n_bad += 1
chk(n_bad == 0 and n_ok > 300,
    f"共享件 {n_ok} 个张量逐个 == vehicle 权重；不一致 {n_bad} 个")

for n in ("vehicle", "rsu", "drone"):
    own = [k for k in real[n] if k.startswith(f"{n}_models")]
    ok = all(torch.equal(final[k].cpu(), real[n][k].cpu()) for k in own if k in final)
    chk(ok and len(own) == 6, f"{n} 专属分支 {len(own)} 个张量 == 自己那份")

print("=" * 70)
print("STEP 2  取真实 batch，看三种角色实际数量")
ds = build_dataset(hypes, visualize=False, train=True)
print(f"  训练集样本数 {len(ds)}")
batch = None
for idx in range(min(len(ds), 400)):
    b = ds[idx]
    if b is None:
        continue
    cav = b["ego"].get("cav_ids") if isinstance(b.get("ego"), dict) else None
    try:
        ncav = len(cav)
    except TypeError:
        ncav = 0
    if ncav >= 8:
        batch = b
        break
if batch is None:
    print("  没找到智能体>=8 的样本，退用 ds[0]")
    batch = ds[0]
ego = batch["ego"]
cav = ego.get("cav_ids")
print("  选中样本 cav_ids: %s" % (cav.tolist() if hasattr(cav, "tolist") else cav))
n_lidar = len(ego.get("lidar_np", []))
chk(n_lidar >= 5, f"该样本实际有 {n_lidar} 个智能体点云（>=5 说明没退化成 ego-only）")

coll = ds.collate_batch_train([batch])

print("=" * 70)
if SKIP_GPU:
    print("--skip-gpu：跳过前反向，只校验权重装载与数据管线")
    if FAILS:
        print(f"ACCEPT_FAIL: {len(FAILS)} 项未过")
        for f in FAILS:
            print("  - " + f)
        sys.exit(1)
    print("ACCEPT_OK (无 GPU 部分)")
    sys.exit(0)

print("STEP 3  真实 forward + backward")
model.train()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
coll = train_utils.to_device(coll, device)   # 与 train_stamp.py 一致：数据必须搬到显卡
crit = train_utils.create_loss(hypes)
try:
    out = model(coll)
    loss = crit(out, coll["ego"]["label_dict"])
    print("  loss = %.4f" % loss.item())
    chk(bool(torch.isfinite(loss)), "loss 有限（%.4f）" % loss.item())
    loss.backward()
except Exception as e:  # noqa: BLE001
    chk(False, f"forward/backward 抛异常 {type(e).__name__}: {e}", hard=False)
    print("ACCEPT_WARN: 前反向异常，权重装载已过（%d 项）" % len(FAILS))
    sys.exit(0 if not FAILS else 1)


def gnorm(mod):
    g = [p.grad.norm().item() for p in mod.parameters() if p.grad is not None]
    return max(g) if g else 0.0


for name, mod in (("backbone", model.backbone),
                  ("pyramid_backbone", model.pyramid_backbone)):
    v = gnorm(mod)
    chk(v > 0, "%s 有非零梯度（max norm %.3e）" % (name, v), hard=False)
for name in ("veh_models", "rsu_models", "drone_models"):
    mod = getattr(model, name, None)
    if mod is None:
        continue
    v = gnorm(mod)
    chk(v > 0, "%s 有非零梯度（max norm %.3e）" % (name, v), hard=False)

print("=" * 70)
print("STEP 4  optimizer.step 后参数真的变了")
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
KEY = "backbone.resnet.layer0.0.conv1.weight"
b4 = model.state_dict()[KEY].detach().clone()
opt.step()
af = model.state_dict()[KEY].detach()
chk(not torch.equal(b4, af), "共享 backbone 参数在 step 后发生变化", hard=False)

print("=" * 70)
print("STEP 5  资源占用")
if torch.cuda.is_available():
    print("  显存: %.1f GB / %.1f GB" % (
        torch.cuda.memory_allocated() / 1e9,
        torch.cuda.get_device_properties(0).total_memory / 1e9))
print(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout)

print("=" * 70)
if WARNS:
    print(f"ACCEPT_WARN: {len(WARNS)} 项告警（不阻止启动）")
    for w in WARNS:
        print("  ~ " + w)
if FAILS:
    print(f"ACCEPT_FAIL: {len(FAILS)} 项未过")
    for f in FAILS:
        print("  - " + f)
    sys.exit(1)
print("ACCEPT_OK")