#!/usr/bin/env python3
"""AirV2X 断点续传下载器（不依赖 aria2）。

核心思路：.tgz 是压缩数据，随机内容几乎不可能出现整块全零。
所以「8MB 块全为 0」= 这块还没下（aria2 预分配留下的空洞）。
据此可以精确跳过已下载部分，并用任意高并发补齐。

每个请求都重新访问 hf-mirror 原始 URL（自动跟随 302 拿新签名），
因此不会出现 aria2 那种签名过期后全部 403 的问题。
"""
import os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request

BASE = "https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST = "/mnt/data/airv2x_raw"
BLOCK = 8 * 1024 * 1024
WORKERS = 48          # 全局并发请求数
UA = {"User-Agent": "Mozilla/5.0"}

FILES = ([f"train/train.tgz.part-{p}" for p in "abcdefgh"] +
         [f"val/val.tgz.part-{p}" for p in "abcd"])

_lock = threading.Lock()
_stats = {"done": 0, "total": 0, "bytes": 0}
_t0 = time.time()

def log(m):
    print(f"[{time.strftime('%F %T')}] {m}", flush=True)

def head_size(url, tries=8):
    """用 Range 0-0 拿总大小（HEAD 会被 CDN 拒绝；TLS 偶发 EOF 需重试）"""
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                r.read()
                if "/" in cr:
                    return int(cr.split("/")[-1])
                cl = r.headers.get("Content-Length")
                if cl and int(cl) > 1:
                    return int(cl)
        except Exception as e:
            if a == tries - 1:
                log(f"!! 取大小失败 {url.split('/')[-1]}: {type(e).__name__}")
                return 0
            time.sleep(3 + a * 2)
    return 0

def is_zero(path, off, length):
    with open(path, "rb") as f:
        f.seek(off)
        remain = length
        while remain > 0:
            chunk = f.read(min(1 << 20, remain))
            if not chunk:
                return True
            if chunk.count(0) != len(chunk):
                return False
            remain -= len(chunk)
    return True

def fetch(url, start, end, path, tries=8):
    need = end - start + 1
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != need:
                raise IOError(f"len {len(data)} != {need}")
            with _lock:
                with open(path, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                _stats["done"] += 1
                _stats["bytes"] += need
            return need
        except Exception as e:
            if a == tries - 1:
                log(f"!! 失败 {os.path.basename(path)} @{start}: {str(e)[:80]}")
                return 0
            time.sleep(2 + a * 2)
    return 0

def process(rel):
    url = f"{BASE}/{rel}"
    name = os.path.basename(rel)
    path = os.path.join(DEST, name)
    size = head_size(url)
    if size <= 0:
        log(f"!! {name} 拿不到大小"); return
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.truncate(size)
    else:
        cur = os.path.getsize(path)
        if cur != size:
            if cur < size:
                with open(path, "r+b") as f:
                    f.truncate(size)
            else:
                log(f"!! {name} 本地比远端大，跳过"); return

    blocks = [(i * BLOCK, min((i + 1) * BLOCK - 1, size - 1))
              for i in range((size + BLOCK - 1) // BLOCK)]
    todo = []
    for s, e in blocks:
        if is_zero(path, s, e - s + 1):
            todo.append((s, e))
    with _lock:
        _stats["total"] += len(todo)
    log(f"{name}: {size/1e9:.1f}GB, {len(blocks)} 块, 待补 {len(todo)} 块")

    if not todo:
        for suf in (".aria2", ".state.json"):
            p = path + suf
            if os.path.exists(p):
                os.remove(p)
        log(f"{name}: 已完整")
        return

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, url, s, e, path) for s, e in todo]
        for fu in as_completed(futs):
            fu.result()

    # 复查
    still = [ (s,e) for s,e in blocks if is_zero(path, s, e-s+1) ]
    if still:
        log(f"⚠️ {name} 仍有 {len(still)} 块全零，可能失败")
    else:
        for suf in (".aria2", ".state.json"):
            p = path + suf
            if os.path.exists(p):
                os.remove(p)
        log(f"✅ {name} 完成")

def main():
    os.makedirs(DEST, exist_ok=True)
    log(f"=== 开始，并发 {WORKERS} ===")
    for rel in FILES:
        try:
            process(rel)
        except Exception as e:
            log(f"!! {rel} 异常: {type(e).__name__}: {str(e)[:100]}")
        tot = _stats["bytes"] / 1e6
        el = time.time() - _t0
        log(f"累计下载 {tot:.0f} MB, 平均 {tot/el:.2f} MB/s")
    log("=== 全部结束 ===")
    os.system(f"du -cB1 {DEST}/*.part-* 2>/dev/null | tail -1")

if __name__ == "__main__":
    main()
