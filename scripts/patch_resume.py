p = 'scripts/train.py'
s = open(p).read()
# 1) add elapsed offset init
s = s.replace(
    "    start_step, tokens_seen, t0 = 0, 0, time.monotonic()",
    "    elapsed_offset = 0.0\n    start_step, tokens_seen, t0 = 0, 0, time.monotonic()"
)
# 2) on resume, restore elapsed offset from checkpoint
s = s.replace(
    "        start_step = ck['step'] + 1; tokens_seen = ck['tokens_seen']",
    "        start_step = ck['step'] + 1; tokens_seen = ck['tokens_seen']\n        elapsed_offset = ck.get('elapsed_sec', 0.0)"
)
# 3) save elapsed_sec into checkpoint
s = s.replace(
    "                            tokens_seen=tokens_seen, config=cfg,",
    "                            tokens_seen=tokens_seen, elapsed_sec=elapsed, config=cfg,"
)
# 4) make all elapsed computations cumulative
s = s.replace("elapsed = time.monotonic() - t0", "elapsed = time.monotonic() - t0 + elapsed_offset")
s = s.replace("now = time.monotonic() - t0", "now = time.monotonic() - t0 + elapsed_offset")
# 5) skip checkpoints that are already passed (<= elapsed_offset)
s = s.replace(
    "    next_ckpt = sorted(ckpt_times)[0]",
    "    next_ckpt = min([t for t in sorted(ckpt_times) if t > elapsed_offset], default=max_seconds + 1)"
)
s = s.replace(
    "            nxt = [t for t in ckpt_times if t > elapsed]",
    "            nxt = [t for t in ckpt_times if t > elapsed]"
)
open(p, 'w').write(s)
print('patched')
