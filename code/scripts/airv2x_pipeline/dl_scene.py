#!/usr/bin/env python3
"""AirV2X val 目标场景下载器（2026-11-30 重建版）

只下 val.tgz.part-aa（29 GB，目标场景 2025_05_06_08_16_50 在其开头），
48 并发分块 + 断点续传，下完立刻解压目标场景、再删原始包。

为什么这么设计：
  - 单流实测 0.84 MB/s（117 GB 要 39 小时），必须并发；
  - 目标场景 1223 帧就在 part-aa 里（已验证前 40 MB 即出现 timestamp_000570）；
  - 解压只取 val/2025_05_06_08_16_50/，其余丢掉。

用法：python dl_scene.py [--out /root/dl] [--dest /root/airv2x]
"""
import argparse
import os
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request

BASE = "https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
PART = "val/val.tgz.part-aa"
SCENE = "val/2025_05_06_08_16_50"
BLOCK = 8 * 1024 * 1024
WORKERS = 48
UA = {"User-Agent": "Mozilla/5.0"}

_lock = threading.Lock()
_done = {"n": 0, "total": 0, "bytes": 0}
_t0 = time.time()


def log(m):
    print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def size_of(url, tries=8):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                r.read()
                if "/" in cr:
                    return int(cr.split("/")[-1])
        except Exception as e:
            log(f"size 重试 {a+1}: {e}")
            time.sleep(2)
    raise RuntimeError("无法获取文件大小")


def fetch_block(url, i, blk, out):
    """下载第 i 块到 out（支持断点：已有且大小正确就跳过）"""
    start = i * blk
    end = min(start + blk, _done["total"]) - 1
    want = end - start + 1
    if os.path.exists(out) and os.path.getsize(out) == want:
        with _lock:
            _done["n"] += 1
            _done["bytes"] += want
        return
    for a in range(6):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != want:
                raise IOError(f"块 {i} 长度 {len(data)} != {want}")
            tmp = out + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, out)
            with _lock:
                _done["n"] += 1
                _done["bytes"] += want
                if _done["n"] % 200 == 0:
                    sp = _done["bytes"] / max(1e-9, time.time() - _t0) / 1e6
                    log(f"进度 {_done['n']}/{_done['total_blocks']} 块 "
                        f"{_done['bytes']/1e9:.2f} GB {sp:.1f} MB/s")
            return
        except Exception as e:
            if a == 5:
                raise
            time.sleep(1.5 * (a + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/dl")
    ap.add_argument("--dest", default="/root/airv2x")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    url = f"{BASE}/{PART}"
    log(f"获取大小: {url}")
    total = size_of(url)
    _done["total"] = total
    blk = BLOCK
    nblk = (total + blk - 1) // blk
    _done["total_blocks"] = nblk
    log(f"文件 {total/1e9:.2f} GB, {nblk} 块 × 8 MB, {WORKERS} 并发")

    bdir = os.path.join(args.out, "blocks")
    os.makedirs(bdir, exist_ok=True)
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_block, url, i, blk, os.path.join(bdir, f"{i:06d}"))
                for i in range(nblk)]
        for f in as_completed(futs):
            f.result()
    log(f"下载完成 {time.time()-t1:.0f}s，开始拼接")

    tar_path = os.path.join(args.out, "part-aa.tgz")
    with open(tar_path, "wb") as out:
        for i in range(nblk):
            with open(os.path.join(bdir, f"{i:06d}"), "rb") as fh:
                out.write(fh.read())
    log(f"拼接完成 {os.path.getsize(tar_path)/1e9:.2f} GB，开始解压目标场景")

    os.makedirs(args.dest, exist_ok=True)
    nf = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not (m.name == SCENE or m.name.startswith(SCENE + "/")):
                continue
            tf.extract(m, args.dest)
            nf += 1
            if nf % 2000 == 0:
                log(f"解压 {nf} 项 …")
    log(f"解压完成 {nf} 项 → {args.dest}/{SCENE}")

    # 清中间文件（R13：能重生的只留必要的一份）
    import shutil
    shutil.rmtree(bdir, ignore_errors=True)
    os.remove(tar_path)
    log("已清理中间文件（分块 + 原始包）")


if __name__ == "__main__":
    main()
