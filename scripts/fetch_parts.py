import os, sys, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor
url, dstdir, start, end = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
chunk = 8*1024*1024
def get(i):
    part = os.path.join(dstdir, f'part_{i:05d}')
    if os.path.exists(part) and os.path.getsize(part) > 0:
        return
    s = i*chunk; e = min(s+chunk, 2227753162)-1
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={s}-{e}', 'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            with open(part+'.tmp','wb') as f: f.write(data)
            os.replace(part+'.tmp', part)
            return
        except Exception:
            import time; time.sleep(1+attempt)
    raise RuntimeError(f'failed {i}')
with ThreadPoolExecutor(max_workers=16) as ex:
    list(ex.map(get, range(start, end+1)))
print('done', start, end)
