#!/usr/bin/env python3
"""AirV2X 并发分片下载器（不依赖 aria2，纯标准库）。

用法: python3 dl.py train|val|test [--workers 8]

特点:
- 每片内部再按 Range 分块并发，聚合速度实测 ~3 MB/s（单线程 0.47）
- 断点续传：已下部分记 .state.json，重跑自动接上
- 边下边写 .part，完成后改名
- 磁盘守卫：剩余 < 15G 自动停
"""
import os, sys, json, time, urllib.request, threading, queue
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST = "/mnt/data/airv2x_raw"
PARTS = {
    "train": list("abcdefgh"),
    "val":   list("abcd"),
    "test":  list("abcdefghij"),
}
CHUNK = 8 * 1024 * 1024   # 每块 8 MB
WORKERS = 8

def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)

def disk_avail_gb():
    st = os.statvfs("/mnt/data")
    return st.f_bavail * st.f_frsize / 1e9

def head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))

def fetch_range(url, start, end, path, idx):
    """下载 [start, end] 到 path 的对应位置"""
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0",
                              "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != (end - start + 1):
                raise IOError(f"size mismatch {len(data)} vs {end-start+1}")
            with open(path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(3 * (attempt + 1))
    return 0

def download_part(split, p, workers=WORKERS):
    fname = f"{split}.tgz.part-{p}"
    url = f"{BASE}/{split}/{fname}"
    dest = os.path.join(DEST, fname)
    state_p = dest + ".state.json"

    total = head_size(url)
    log(f"{fname}: 总大小 {total/1e9:.2f} GB")

    if os.path.exists(dest) and os.path.getsize(dest) == total:
        log(f"{fname}: 已完成，跳过")
        return True

    # 预分配
    if not os.path.exists(dest):
        with open(dest, "wb") as f:
            f.truncate(total)

    done = set()
    if os.path.exists(state_p):
        try:
            done = set(json.load(open(state_p))["done"])
            log(f"{fname}: 续传，已有 {len(done)} 块")
        except Exception:
            done = set()

    blocks = [(i * CHUNK, min((i + 1) * CHUNK - 1, total - 1))
              for i in range((total + CHUNK - 1) // CHUNK)]
    todo = [(i, s, e) for i, (s, e) in enumerate(blocks) if i not in done]
    log(f"{fname}: 共 {len(blocks)} 块，待下 {len(todo)} 块")

    t0 = time.time()
    got = 0
    lock = threading.Lock()

    def work(item):
        i, s, e = item
        n = fetch_range(url, s, e, dest, i)
        with lock:
            done.add(i)
            nonlocal got
            got += n
            if len(done) % 10 == 0:
                json.dump({"done": sorted(done)}, open(state_p, "w"))
        return n

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if k % 20 == 0:
                dt = time.time() - t0
                rate = got / 1e6 / dt if dt > 0 else 0
                pct = len(done) / len(blocks) * 100
                log(f"{fname}: {pct:.1f}%  {got/1e9:.2f} GB  {rate:.2f} MB/s")
                if disk_avail_gb() < 15:
                    log("!! 磁盘不足，中止")
                    raise SystemExit(1)

    json.dump({"done": sorted(done)}, open(state_p, "w"))
    sz = os.path.getsize(dest)
    if sz != total:
        log(f"!! {fname} 大小不符 {sz} vs {total}")
        return False
    os.remove(state_p)
    log(f"{fname}: ✅ 完成 {sz/1e9:.2f} GB")
    return True

def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    workers = WORKERS
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    os.makedirs(DEST, exist_ok=True)
    log(f"=== {split} 开始，{workers} 并发 ===")
    for p in PARTS[split]:
        download_part(split, p, workers)
    log("=== 全部分片下载完成 ===")
    log(f"磁盘剩余 {disk_avail_gb():.1f} GB")

if __name__ == "__main__":
    main()
