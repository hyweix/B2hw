"""End-to-end throughput benchmark: knobs = sequence length / attention kernel / precision."""
from __future__ import annotations

import argparse
import json
import os
import timeit

import torch
import torch.nn.functional as F

import cs336_basics.model as model_mod
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import clip_gradient


def flash_sdpa(Q, K, V, mask=None):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


def time_mode(model, opt, x, y, precision, vocab, mode, warmup, steps):
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(precision == "bf16")):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab).float(), y.reshape(-1))
        if mode in ("forward_backward", "full"):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradient(list(model.parameters()), 1.0)
        if mode == "full":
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
    return dict(mode=mode, mean_ms=round(mean, 3), std_ms=round(std, 3),
                min_ms=round(min(ts), 3), max_ms=round(max(ts), 3),
                tokens_per_sec=round(x.numel() / (mean / 1000.0), 1))


def run_one(spec, args):
    orig = model_mod.scaled_dot_product_attention
    if spec["attn"] == "flash":
        model_mod.scaled_dot_product_attention = flash_sdpa
    try:
        torch.manual_seed(0)
        model = BasicsTransformerLM(
            vocab_size=args.vocab_size, context_length=spec["seq"],
            d_model=spec["d_model"], num_layers=spec["num_layers"],
            num_heads=spec["num_heads"], d_ff=spec["d_ff"],
            rope_theta=10000.0,
        ).cuda()
        opt = AdamW(model.parameters(), lr=1e-3)
        data = torch.randint(0, args.vocab_size, (args.batch, spec["seq"] + 1), device="cuda")
        x, y = data[:, :-1], data[:, 1:]
        out = {"config": spec}
        for mode in ("forward", "forward_backward", "full"):
            out[mode] = time_mode(model, opt, x, y, spec["precision"],
                                  args.vocab_size, mode, spec.get("warmup", args.warmup), args.steps)
        return out
    finally:
        model_mod.scaled_dot_product_attention = orig
        del model, opt
        torch.cuda.empty_cache()


def build_grid(which):
    grid = []
    small = dict(d_model=512, num_layers=10, num_heads=8, d_ff=2048)
    if which in ("all", "knobs"):
        for seq in (128, 256, 512):
            for prec in ("fp32", "bf16"):
                for attn in ("naive", "flash"):
                    s = dict(small)
                    s.update(seq=seq, precision=prec, attn=attn, label="small52M")
                    grid.append(s)
    if which in ("all", "size"):
        sizes = {
            "A2-small": dict(d_model=768, num_layers=12, num_heads=12, d_ff=3072),
            "A2-medium": dict(d_model=1024, num_layers=24, num_heads=16, d_ff=4096),
            "A2-large": dict(d_model=1280, num_layers=36, num_heads=20, d_ff=5120),
        }
        for name, dims in sizes.items():
            s = dict(dims)
            s.update(seq=512, precision="bf16", attn="flash", label=name)
            grid.append(s)
    if which in ("all", "warmup"):
        for w in (0, 1, 2, 5):
            s = dict(small)
            s.update(seq=256, precision="bf16", attn="flash", warmup=w, label="warmup")
            grid.append(s)
    return grid


def write_tables(results, args, path):
    lines = ["# Throughput benchmark results", "",
             f"batch={args.batch}, vocab={args.vocab_size}, steps={args.steps}, warmup={args.warmup} (unless overridden)", "",
             "All timings are CUDA-synchronized mean +/- std over measurement steps (ms).", ""]

    def table(title, subset, cols):
        lines.extend(["## " + title, "", "| " + " | ".join(cols) + " |",
                      "|" + "---|" * len(cols), ""])
        for r in subset:
            if r.get("oom"):
                continue
            c = r["config"]
            vals = []
            for col in cols:
                if col in ("label", "seq", "precision", "attn", "warmup"):
                    vals.append(str(c.get(col, args.warmup)))
                elif col == "fwd":
                    vals.append(f"{r['forward']['mean_ms']:.1f}±{r['forward']['std_ms']:.1f}")
                elif col == "fwd+bwd":
                    vals.append(f"{r['forward_backward']['mean_ms']:.1f}±{r['forward_backward']['std_ms']:.1f}")
                elif col == "full":
                    vals.append(f"{r['full']['mean_ms']:.1f}±{r['full']['std_ms']:.1f}")
                elif col == "tok/s":
                    vals.append(f"{r['full']['tokens_per_sec']:.0f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    knob = [r for r in results if r["config"]["label"] == "small52M"]
    size = [r for r in results if r["config"]["label"] in ("A2-small", "A2-medium", "A2-large")]
    warm = [r for r in results if r["config"]["label"] == "warmup"]
    if knob:
        table("Knob sweep: sequence length / precision / attention (small 52M)",
              knob, ["seq", "precision", "attn", "fwd", "fwd+bwd", "full", "tok/s"])
    if size:
        table("Model-size sweep (seq=512, bf16, flash SDPA)",
              size, ["label", "fwd", "fwd+bwd", "full", "tok/s"])
    if warm:
        table("Warmup ablation (small 52M, seq=256, bf16, flash, full step)",
              warm, ["warmup", "fwd", "fwd+bwd", "full"])
    with open(path, "w") as f:
        f.write("\n".join(lines))


def make_plot(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plot skipped:", e)
        return
    knob = [r for r in results if r["config"]["label"] == "small52M"]
    if not knob:
        return
    styles = {("fp32", "naive"): "o-", ("fp32", "flash"): "s-",
              ("bf16", "naive"): "o--", ("bf16", "flash"): "s--"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, (key, ykey, title) in zip(axes, [
        ("forward", "mean_ms", "Forward"),
        ("forward_backward", "mean_ms", "Forward+Backward"),
        ("full", "tokens_per_sec", "Full step (tokens/s)"),
    ]):
        for (prec, attn), st in styles.items():
            pts = sorted([(r["config"]["seq"], r[key][ykey]) for r in knob
                          if r["config"]["precision"] == prec and r["config"]["attn"] == attn])
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], st, label=f"{prec}/{attn}")
        ax.set_xlabel("sequence length")
        ax.set_ylabel("ms" if ykey == "mean_ms" else "tokens/s")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--which", choices=["all", "knobs", "size", "warmup"], default="all")
    ap.add_argument("--out", default="runs/benchmark")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = build_grid(args.which)
    results = []
    for i, spec in enumerate(grid):
        print(f"[{i+1}/{len(grid)}] {spec.get('label')} seq={spec['seq']} {spec['precision']}/{spec['attn']}"
              + (f" warmup={spec['warmup']}" if "warmup" in spec else ""), flush=True)
        try:
            r = run_one(spec, args)
            results.append(r)
            print(f"    fwd {r['forward']['mean_ms']:.1f}ms  fwd+bwd {r['forward_backward']['mean_ms']:.1f}ms  "
                  f"full {r['full']['mean_ms']:.1f}ms  {r['full']['tokens_per_sec']:.0f} tok/s", flush=True)
        except torch.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            results.append({"config": spec, "oom": True})
            print("    OOM (skipped): GPU shared with other processes", flush=True)

    with open(os.path.join(args.out, "throughput_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_tables(results, args, os.path.join(args.out, "throughput_table.md"))
    make_plot(results, os.path.join(args.out, "knobs_plot.png"))
    print("saved results to", args.out)


if __name__ == "__main__":
    main()
