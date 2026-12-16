"""Parallel ranged downloader to speed up HuggingFace file fetches."""
import math, os, sys, threading, time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LOCK = threading.Lock()

def fetch_chunk(url, idx, chunk, total, dst_dir):
    start = idx * chunk
    end = min(start + chunk, total) - 1
    part = os.path.join(dst_dir, f'part_{idx:05d}')
    if os.path.exists(part) and os.path.getsize(part) == end - start + 1:
        return
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != end - start + 1:
                raise IOError(f'short chunk {idx}: {len(data)}')
            tmp = part + '.tmp'
            with open(tmp, 'wb') as f:
                f.write(data)
            os.replace(tmp, part)
            return
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(1 + attempt)

def download(url, dst, nthreads=16, chunk=8*1024*1024):
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers['Content-Length'])
        accept = r.headers.get('Accept-Ranges', '')
    print(f'total={total} accept-ranges={accept}')
    dst_dir = dst + '.parts'
    os.makedirs(dst_dir, exist_ok=True)
    parts = math.ceil(total / chunk)
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        for idx in range(parts):
            ex.submit(fetch_chunk, url, idx, chunk, total, dst_dir)
    with open(dst, 'wb') as out:
        for idx in range(parts):
            with open(os.path.join(dst_dir, f'part_{idx:05d}'), 'rb') as f:
                out.write(f.read())
    print(f'done {dst} {os.path.getsize(dst)}')

if __name__ == '__main__':
    download(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
