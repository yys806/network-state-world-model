#!/usr/bin/env python3
"""测 hf-mirror 的真实并发上限：N 条连接持续 30 秒，看聚合速度。"""
import sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PART = sys.argv[1] if len(sys.argv) > 1 else "train/train.tgz.part-aa"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
SEC = int(sys.argv[3]) if len(sys.argv) > 3 else 30
U = f"https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main/{PART}"

results = []

def worker(i):
    got = 0
    base = 5_000_000_000 + i * 40_000_000
    t_end = time.time() + SEC
    while time.time() < t_end:
        try:
            req = urllib.request.Request(
                U, headers={"Range": f"bytes={base}-{base+7_999_999}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                while True:
                    c = r.read(262144)
                    if not c:
                        break
                    got += len(c)
                    if time.time() > t_end:
                        break
        except Exception:
            time.sleep(0.5)
        base += 40_000_000
    results.append(got)

t0 = time.time()
with ThreadPoolExecutor(max_workers=N) as ex:
    list(ex.map(worker, range(N)))
el = time.time() - t0
tot = sum(results)
print(f"并发 {N}: 总下载 {tot/1e6:.1f} MB / {el:.1f} s = {tot/1e6/el:.2f} MB/s")
print(f"  单连接平均 {tot/N/el/1024:.0f} KB/s")
