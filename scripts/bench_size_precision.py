"""2.1.5(c): fp32 vs bf16 full-step throughput for each Table-1 model size."""
from __future__ import annotations
import argparse
import json
import timeit
import torch
import torch.nn.functional as F

import cs336_basics.model as model_mod
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import clip_gradient

SIZES = {
    "small": dict(d_model=768, num_layers=12, num_heads=12, d_ff=3072),
    "medium": dict(d_model=1024, num_layers=24, num_heads=16, d_ff=4096),
    "large": dict(d_model=1280, num_layers=36, num_heads=20, d_ff=5120),
}


def flash_sdpa(Q, K, V, mask=None):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


def time_cfg(dims, seq, batch, precision, vocab, warmup, steps):
    model_mod.scaled_dot_product_attention = flash_sdpa
    torch.manual_seed(0)
    model = BasicsTransformerLM(
        vocab_size=vocab, context_length=seq, **dims, rope_theta=10000.0,
    ).cuda()
    opt = AdamW(model.parameters(), lr=1e-3)
    data = torch.randint(0, vocab, (batch, seq + 1), device="cuda")
    x, y = data[:, :-1], data[:, 1:]

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(precision == "bf16")):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab).float(), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradient(list(model.parameters()), 1.0)
        opt.step()
        torch.cuda.synchronize()

    for _ in range(warmup):
        step()
    ts = []
    for _ in range(steps):
        t0 = timeit.default_timer()
        step()
        ts.append((timeit.default_timer() - t0) * 1000.0)
    mean = sum(ts) / len(ts)
    std = (sum((t - mean) ** 2 for t in ts) / len(ts)) ** 0.5
    peak = torch.cuda.max_memory_allocated() / 2**30
    return dict(mean_ms=round(mean, 2), std_ms=round(std, 2),
                tok_per_sec=round(batch * seq / (mean / 1000.0), 1),
                peak_gb=round(peak, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--vocab", type=int, default=10000)
    ap.add_argument("--out", default="runs/size_precision.json")
    args = ap.parse_args()
    results = []
    for name, dims in SIZES.items():
        for precision in ("fp32", "bf16"):
            rec = dict(size=name, seq=args.seq, batch=args.batch, precision=precision)
            try:
                rec.update(time_cfg(dims, args.seq, args.batch, precision,
                                    args.vocab, args.warmup, args.steps))
                print(f"{name:7s} {precision:4s} OK  {rec['mean_ms']:.1f}ms  "
                      f"{rec['tok_per_sec']:.0f} tok/s  peak {rec['peak_gb']}GB", flush=True)
            except torch.OutOfMemoryError:
                rec["oom"] = True
                print(f"{name:7s} {precision:4s} OOM", flush=True)
                torch.cuda.empty_cache()
            results.append(rec)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
