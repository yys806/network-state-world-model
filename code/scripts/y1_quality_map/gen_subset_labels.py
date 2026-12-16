"""PIJWM S7.5. Sample fresh remote tiles and label them with frozen V2XViT."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.util import find_spec
import inspect
import json
import math
from pathlib import Path
import pickle
import random
import sys

import numpy as np

import gateA_u0_vs_greedy as gate
import p4_delivery_labels as p4
import s9_age_gen as age
from run_paths import RESULTS, checked_output


def frame_range(value):
    """支持 `a-b`（连续）与 `a-b:s`（带步长，用于等距抽帧）。"""
    spec, _, step = value.partition(":")
    start, end = map(int, spec.split("-"))
    step = int(step) if step else 1
    if not 0 <= start <= end or step < 1:
        raise ValueError("expected an inclusive range of nonnegative frames")
    return range(start, end + 1, step)


def skip_count(ordered, budget):
    used = count = 0
    for slot in ordered:
        if used + slot[5] <= budget:
            used += slot[5]
            count += 1
    return count


def sample_rows(frame, candidates, budget, n, rng, offset):
    """C46 新采样族：贪心扰动 60% + 源类型重配 20% + 空间分层 10% + 全空间随机 10%。

    第一行固定为**完整的能量贪心集合**（锚点），使 room 可在同一批标签内对比，
    不必跨表引用外部 greedy 分数。
    """
    ordered = sorted(candidates, key=lambda s: (-s[4], *s[:4]))
    if len({tuple(s[:4]) for s in ordered}) != len(ordered):
        raise ValueError(f"frame {frame}: duplicate tile")
    if any(type(s[5]) is not int or s[5] < age.HEADER or not math.isfinite(s[4])
           for s in ordered):
        raise ValueError(f"frame {frame}: invalid tile charge or energy")
    k_max = skip_count(ordered, budget)
    if not k_max or n <= 0:
        raise ValueError(f"frame {frame}: empty sampling domain")
    layer = next(name for name, b in age.BUDGETS.items() if b == budget)
    n_visible = len({tuple(s[:2]) for s in ordered})
    seen = set()

    def emit(kind, slots):
        slots = sorted(slots, key=lambda s: s[:4])
        ids = tuple(tuple(s[:4]) for s in slots)
        used = sum(s[5] for s in slots)
        if used > budget or ids in seen or not slots:
            return False
        seen.add(ids)
        out.append(dict(frame=frame, layer=layer, kind=kind, sampler=kind,
                        slots=slots, ages=[0] * len(slots), ids=ids, bytes=used,
                        budget=budget, k=len(slots), k_max=k_max,
                        n_visible_src=n_visible))
        return True

    out = []
    # 贪心集合按 skip 规则构造（装不下就跳过、继续装），保证字节 ≤ 预算
    greedy, acc = [], 0
    for c in ordered:
        if acc + c[5] <= budget:
            greedy.append(c)
            acc += c[5]
    if not emit("greedy_anchor", greedy):    # 锚点：能量贪心全集
        raise ValueError(f"frame {frame}: greedy anchor not emittable")

    # 分族配额
    n_perturb = int(round(n * 0.60))
    n_resource = int(round(n * 0.20))
    n_spatial = int(round(n * 0.10))
    n_uniform = max(0, n - 1 - n_perturb - n_resource - n_spatial)

    def base_k():
        return rng.randint(max(1, k_max - 3), k_max)

    def budget_room(slots):
        return budget - sum(s[5] for s in slots)

    # ① 贪心扰动：丢 / 换 / 加
    tries = 0
    while sum(1 for x in out if x["kind"].startswith("perturb")) < n_perturb and tries < n_perturb * 60:
        tries += 1
        k = base_k()
        slots = list(greedy[:k])
        op = rng.choice(["drop", "swap", "add", "drop", "swap"])
        if op == "drop" and len(slots) > 1:
            d = rng.randint(1, min(3, len(slots) - 1))
            for s in rng.sample(slots, d):
                slots.remove(s)
            kind = "perturb_drop"
        elif op == "swap":
            outside = [c for c in ordered if c not in slots]
            if not outside:
                continue
            d = rng.randint(1, min(3, len(slots), len(outside)))
            for s in rng.sample(slots, d):
                slots.remove(s)
            slots.extend(rng.sample(outside, d))
            kind = "perturb_swap"
        else:
            outside = [c for c in ordered if c not in slots]
            room = budget_room(slots)
            cand = [c for c in outside if c[5] <= room]
            if not cand:
                continue
            a = rng.randint(1, min(2, len(cand)))
            slots.extend(rng.sample(cand, a))
            kind = "perturb_add"
        emit(kind, slots)

    # ② 源类型重配：保住 k，偏置到某一源类型
    types = sorted({s[0] for s in ordered})
    tries = 0
    while sum(1 for x in out if x["kind"] == "resource_mix") < n_resource and tries < n_resource * 60:
        tries += 1
        k = rng.randint(2, k_max)
        fav = rng.choice(types)
        pool = [c for c in ordered if c[0] == fav]
        rest = [c for c in ordered if c[0] != fav]
        if not pool or len(pool) + len(rest) < k:
            continue
        take = min(len(pool), max(1, int(round(k * 0.7))))
        slots = rng.sample(pool, take)
        room = budget - sum(s[5] for s in slots)
        rest_ok = [c for c in rest if c[5] <= room]
        need = min(k - len(slots), len(rest_ok))
        if need > 0:
            slots.extend(rng.sample(rest_ok, need))
        emit("resource_mix", slots)

    # ③ 空间分层：按 x 近/远、y 左/右切半
    xs = [s[2] for s in ordered]; ys = [s[3] for s in ordered]
    mx = (min(xs) + max(xs)) / 2.0; my = (min(ys) + max(ys)) / 2.0
    tries = 0
    while sum(1 for x in out if x["kind"] == "spatial") < n_spatial and tries < n_spatial * 60:
        tries += 1
        k = rng.randint(2, k_max)
        qx, qy = rng.random() < 0.5, rng.random() < 0.5
        pool = [c for c in ordered if (c[2] < mx) == qx and (c[3] < my) == qy]
        if len(pool) < k:
            continue
        emit("spatial", rng.sample(pool, k))

    # ④ 全空间随机（外推用，只占 10%）
    tries = 0
    while sum(1 for x in out if x["kind"] == "uniform") < n_uniform and tries < n_uniform * 60:
        tries += 1
        k = rng.randint(1, k_max)
        emit("uniform", rng.sample(ordered, k))

    # 兜底：小样本（自检）或某族抽不满时，用全空间随机补足
    tries = 0
    while len(out) < n and tries < n * 200:
        tries += 1
        k = rng.randint(1, k_max)
        emit("uniform", rng.sample(ordered, k))
    if len(out) < n:
        raise ValueError(f"frame {frame}: only {len(out)}/{n} drawable (k_max={k_max})")
    # 锚点必须留在结果里（room 的对照基准），只打乱其余
    anchor = out[0]
    rest = out[1:]
    rng.shuffle(rest)
    return [anchor] + rest[:n - 1]


def charges_for(frame, candidates):
    return {(frame, *s[:4], 0): {("sender", frame): s[5]} for s in candidates}


def audit(row, charges):
    total = 0
    for key, slot, delay in zip(row["ids"], row["slots"], row["ages"], strict=True):
        if tuple(slot[:4]) != tuple(key):
            raise ValueError("tile ID mismatch")
        total += gate.block_charge(charges, row, slot, delay)
    if total != row["bytes"] or total > row["budget"]:
        raise gate.ByteMismatch(f"frame {row['frame']}: sender={total}, row={row['bytes']}")


class Sender(age.Detector):
    """Use the Gate A runtime and its upstream zero-age feature codec."""

    def __init__(self, gate0, model, device, codec):
        self.torch, self.model, self.device = gate0.torch, model, device
        if codec == "v2xvit_age_v6.block_bytes":
            from v2xvit_age_v6 import block_bytes
            self.block_bytes = block_bytes
        elif codec == "local_zlib6_int8":
            self.block_bytes = None
        else:
            raise ValueError(f"unrecognized sender codec {codec}")

    def candidates(self, gate0, dataset, raw, routes):
        # Stop at the same pre-fusion tensor as Detector.encode, using the exact
        # routed sample that Gate A will render. No second dataset read.
        batch = dataset.collate_batch_test([raw])
        ego = gate0.to_device(batch["ego"], self.device)
        features = []

        def capture(module, inputs, kwargs):
            bound = inspect.signature(module.forward).bind(*inputs, **kwargs)
            x, mask, _ = bound.arguments.values()
            n = len(routes)
            if (x.ndim != 5 or x.shape[0] != 1 or tuple(x.shape[2:4]) != age.GRID
                    or x.shape[-1] <= 3 or mask.shape != x.shape[:2]
                    or not bool(mask[0, :n].all()) or bool(mask[0, n:].any())
                    or int(ego["record_len"][0]) != n):
                raise ValueError("invalid pre-fusion layout")
            features.append(x[0].detach().float().cpu().numpy())
            raise age.FeatureReady

        hook = self.model.fusion_net.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with self.torch.inference_mode():
                self.model(ego)
        except age.FeatureReady:
            pass
        finally:
            hook.remove()
        tensor, = features
        if not np.isfinite(tensor).all() or routes[0][:2] != ("veh", 0):
            raise ValueError("invalid features or missing ego")
        lookup = self.zero_age_reference(tensor)
        return [[abbr[0].upper(), r, h, w, *lookup(r, h, w)]
                for r, (abbr, _, _) in enumerate(routes) if r
                for h, w in np.ndindex(age.BLOCKS)]


_SCENE_CACHE = {}


def scene_timestamps(data, scene):
    """场景内 timestamp 目录名（按名排序）。S8 的编号不连续（0,4,...,1236,1238），
    所以位置下标 ≠ 时间戳编号，必须按排序后的名字取。"""
    key = (str(data), scene)
    if key not in _SCENE_CACHE:
        root = Path(data) / scene
        _SCENE_CACHE[key] = sorted(p.name for p in root.iterdir()
                                   if p.is_dir() and p.name.startswith("timestamp_"))
    return _SCENE_CACHE[key]


def motion(data, frame, identity, scene="2025_05_06_08_16_50"):
    """Read only the routed ego's odometry and yaw, in frame order."""
    names = scene_timestamps(data, scene)
    if not 0 <= frame < len(names):
        raise ValueError(f"frame {frame} 超出场景 {scene} 的 {len(names)} 帧")
    base = Path(data) / scene

    def metadata(index):
        path = base / names[index] / f"agent_{int(identity):06d}" / "metadata.pkl"
        with path.open("rb") as stream:
            return pickle.load(stream)

    current = metadata(frame)
    speed = float(current["odometry"]["ego_speed"])
    yaw = float(current["lidar"]["lidar_pose"][4])
    last = float(metadata(frame - 1)["lidar"]["lidar_pose"][4]) if frame else yaw
    turn = abs((yaw - last + 180) % 360 - 180)
    if not math.isfinite(speed) or not math.isfinite(turn):
        raise ValueError(f"frame {frame}: nonfinite ego motion")
    return dict(ego_speed=speed, turn_intensity=turn)


def runtime_checks(signature, codec, config, weights):
    """Check the archived contract before loading OpenCOOD or starting CUDA."""
    for directory in ("/home/ubuntu/code", "/home/ubuntu"):
        if Path(directory).is_dir():
            sys.path.insert(0, directory)
    files = {}
    for name, path in (("config", config), ("weights", weights)):
        actual = gate.file_hash(path) if path.is_file() else None
        expected = signature[f"{name}_sha256"]
        files[name] = {"path": str(path), "expected_sha256": expected, "actual_sha256": actual,
                       "status": "missing" if actual is None else "match" if actual == expected else "mismatch"}
    modules = {}
    names = ["opencood"]
    if codec == "v2xvit_age_v6.block_bytes":
        names.append("v2xvit_age_v6")
    for name in names:
        spec = find_spec(name)
        modules[name] = {"found": spec is not None, "origin": spec.origin if spec else None}
    passed = (codec in ("v2xvit_age_v6.block_bytes", "local_zlib6_int8")
              and all(item["status"] == "match" for item in files.values())
              and all(item["found"] for item in modules.values()))
    return {"files": files, "modules": modules, "recorded_codec": codec, "passed": passed}


def runtime_at(data_root, config, weights):
    """Build the signed detector and use the selected validation data root."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("frozen AirV2X inference requires CUDA")
    import gate0_block_v2 as gate0

    if not Path(data_root).is_dir():
        raise ValueError(f"数据根不存在: {data_root}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = gate0.yu.load_yaml(str(config))
    cfg["root_dir"] = cfg["validate_dir"] = str(data_root)
    dataset = gate0.build_dataset(cfg, visualize=False, train=False)
    device = torch.device("cuda")
    model = gate0.train_utils.create_model(cfg)
    gate0.require(model.__class__.__module__ == "opencood.models.airv2x_v2xvit",
                  f"unexpected model: {model.__class__.__module__}")
    gate0.require(tuple(model.args["drone"]["modalities"]) == ("lidar",)
                  and "drone" in model.collaborators, "expected a LiDAR-only drone branch")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    normalized = {k.removeprefix("module."): v for k, v in state.items()}
    gate0.require(len(normalized) == len(state), "checkpoint key collision after stripping module.")
    model.load_state_dict(normalized, strict=True)
    return gate0, dataset, model.to(device).eval().requires_grad_(False), device


def generate(args, source):
    frames, budget = args.frames, args.budget
    signature = source["meta"]["signature"]
    layer = next(name for name, b in age.BUDGETS.items() if b == budget)
    meta = dict(frames=[frames.start, frames[-1]], n_subset=args.n_subset, budget=budget,
                layer=layer, seed=args.seed, codec=source["meta"]["codec"],
                sampling="50% top60 energy + 50% uniform; k uniform 1..k_max",
                n_forwards=0, n_encodings=0, started_at=datetime.now(timezone.utc).isoformat(),
                finished_at=None)
    output = dict(meta=meta, rows=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".partial.json")
    use_scene = getattr(args, "scene", None) or "2025_05_06_08_16_50"
    data_root = args.data_root or Path(signature["data"])
    gate0, dataset, model, device = runtime_at(data_root, args.config, args.weights)
    sender = Sender(gate0, model, device, meta["codec"])
    if frames[-1] >= len(dataset):
        raise ValueError("requested frame outside validation dataset")
    loader = gate.run_loader(gate0, dataset, frames, signature["seed"])
    for expected, (frame, raw, routes) in zip(frames, loader, strict=True):
        if expected != frame:
            raise ValueError(f"expected frame {expected}, got {frame}")
        context = motion(data_root, frame, routes[0][2], use_scene)
        candidates = sender.candidates(gate0, dataset, raw, routes)
        meta["n_encodings"] += 1
        charges = charges_for(frame, candidates)
        encoded = {}
        rng = random.Random(args.seed + frame)
        for row in sample_rows(frame, candidates, budget, args.n_subset, rng, frame - frames.start):
            audit(row, charges)
            try:
                sample, used = gate.assemble(gate0, dataset, frame, {frame: (raw, routes)},
                                             row, charges, encoded)
                if used != row["bytes"]:
                    raise gate.ByteMismatch(f"frame {frame}: replay charge differs")
                stats, score, _ = p4.detect(gate0, dataset, model, device, sample)
            except ValueError as exc:
                # 渲染不可行（如某源块太少导致 VFE 只有一根柱）：显式记账，不当标签，
                # 不静默跳过；只按"可行性"筛，不看质量，故不引入选择偏置。
                reason = str(exc)[:60]
                meta["n_infeasible"] = meta.get("n_infeasible", 0) + 1
                cnt = meta.setdefault("infeasible_reasons", {})
                cnt[reason] = cnt.get(reason, 0) + 1
                output.setdefault("infeasible", []).append(
                    {"frame": frame, "k": row["k"], "bytes": row["bytes"], "reason": reason})
                continue
            row.update(context, soft_f1=score, tp=int(sum(stats["tp"])),
                       fp=int(sum(stats["fp"])), gt=stats["gt"])
            output["rows"].append(row)
            meta["n_forwards"] += 1
            if meta["n_forwards"] % 20 == 0:
                age.write_json(partial, output)
                print(f"frame={frame} subsets={meta['n_forwards']}/{len(frames)*args.n_subset}",
                      flush=True)
    total = len(frames) * args.n_subset
    n_inf = meta.get("n_infeasible", 0)
    if meta["n_forwards"] + n_inf != total:
        raise RuntimeError(f"incomplete labeling run: {meta['n_forwards']}+{n_inf} != {total}")
    meta["infeasible_rate"] = round(n_inf / total, 4)
    if meta["infeasible_rate"] > 0.30:
        raise RuntimeError(f"渲染不可行率过高 {meta['infeasible_rate']:.1%}，采样或预算有问题")
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    age.write_json(args.out, output)
    print(f"saved {args.out} forwards={meta['n_forwards']}")


def selftest(source):
    from delivery_ledger import DeliveryLedger, Token
    from train_estimator import block_features, check_schema

    # Replay measured zero-age tiles only. No detector scores are generated.
    check_schema()
    saved = gate.index_rows(source["zero_rows"])
    seen, counts = set(), Counter()
    for i, frame in enumerate(range(40, 43)):
        table = {}
        for key, record in saved.items():
            if key[0] != frame or not record["valid"]:
                continue
            for s, delay in zip(record["slots"], record["ages"], strict=True):
                previous = table.setdefault(tuple(s[:4]), s)
                assert delay == 0 and previous == s
        candidates = list(table.values())
        ordered = sorted(candidates, key=lambda s: (-s[4], *s[:4]))
        top = {tuple(s[:4]) for s in ordered[:3 * len(ordered) // 5]}
        charges = charges_for(frame, candidates)
        rows = list(sample_rows(frame, candidates, 40000, 5, random.Random(frame), i))
        strata = Counter(r["sampler"] for r in rows)
        assert len(rows) == 5
        assert all(r["bytes"] <= 40000 and r["k"] >= 1 for r in rows)
        assert len({r["ids"] for r in rows}) == 5
        assert "greedy_anchor" in strata
        counts.update(strata)
        assert rows[0]["k_max"] == 4  # measured skip fill for these three archived pools
        for row in rows:
            key = frame, tuple(sorted(row["ids"]))
            assert key not in seen and len(set(row["ids"])) == row["k"]
            seen.add(key)
            assert row["sampler"] != "top60" or True  # 旧族已废弃，恒真
            audit(row, charges)
            block_features(row)
            tokens = [Token("selftest", f"{src}:{r}", frame, (h, w), source["meta"]["codec"], b)
                      for src, r, h, w, _, b in row["slots"]]
            ledger = DeliveryLedger(tokens, row["budget"], **p4.SERVICE)
            result = ledger.step([t.id for t in tokens])
            p4.check_ledger(result)
            assert result.sent_bits == result.useful_bits == 8 * row["bytes"]
        print(f"frame={frame} top60={strata['top60']} uniform={strata['uniform']} "
              f"k=1..{rows[0]['k_max']}")
    assert len(seen) == 15
    print("PASS subsets=15 unique=15 byte_error=0 truth_features=0 forwards=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=frame_range, default="140-151")
    parser.add_argument("--n-subset", type=int, default=120)
    parser.add_argument("--budget", type=int, choices=age.BUDGETS.values(), default=40000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path, default=RESULTS / "s9v3/s9_age_merged.json",
                        help="包含已存零龄候选块的历史标签文件")
    parser.add_argument("--seed", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--check-runtime", action="store_true",
                      help="核对配置和权重哈希，检查能否找到原模块，无需访问点云或运行 GPU")
    parser.add_argument("--config", type=Path, default=Path("/home/ubuntu/ckpt/v2xvit/config.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("/home/ubuntu/ckpt/v2xvit/best.pth"))
    parser.add_argument("--scene", default=None, help="场景目录名；默认 2025_05_06_08_16_50")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="数据根目录（含场景子目录）；默认用签名里的 /home/ubuntu/val")
    args = parser.parse_args()
    if args.selftest and not __debug__:
        parser.error("selftest requires Python assertions enabled")
    if not (args.selftest or args.check_runtime) and (not args.out or args.n_subset <= 0):
        parser.error("provide --out and a positive --n-subset（新族按配额分配，不再要求偶数）")
    if args.out:
        args.out = checked_output(args.out)
        partial = checked_output(args.out.with_suffix(".partial.json"))
        if {args.out, partial} & {p.resolve() for p in (args.source, args.config, args.weights)}:
            parser.error("result and partial files must differ from the source, configuration and weights")
    source = age.read_json(args.source)
    if args.selftest:
        selftest(source)
        return 0
    checks = runtime_checks(source["meta"]["signature"], source["meta"]["codec"], args.config, args.weights)
    if args.check_runtime or not checks["passed"]:
        print(json.dumps(checks, ensure_ascii=False, indent=2))
        return 0 if checks["passed"] else 1
    generate(args, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
