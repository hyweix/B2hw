"""Generate training visualizations from metrics.jsonl."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ema(values, alpha=0.15):
    out = []
    v = values[0] if values else 0.0
    for x in values:
        v = alpha * x + (1 - alpha) * v
        out.append(v)
    return out


def plot_run(metrics_path, outdir, label):
    os.makedirs(outdir, exist_ok=True)
    rows = load_metrics(metrics_path)
    if not rows:
        print("no metrics")
        return
    xs = [r["tokens_seen"] / 1e6 for r in rows]
    train = [r["train_loss"] for r in rows if r.get("train_loss") is not None]
    val = [(r["tokens_seen"] / 1e6, r["val_loss"]) for r in rows if r.get("val_loss") is not None]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs[: len(train)], ema(train), label=f"{label} train (EMA)", linewidth=1.5)
    if val:
        ax.plot([v[0] for v in val], ema([v[1] for v in val]), label=f"{label} val (EMA)", linewidth=1.5)
    ax.set_xlabel("tokens seen (M)")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"{label}: loss vs tokens")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "loss_vs_tokens.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    steps = [r["step"] for r in rows]
    axes[0].plot(steps, [r["tok_per_sec"] for r in rows], color="tab:blue")
    axes[0].set_ylabel("tokens / sec")
    axes[0].grid(alpha=0.3)
    axes[1].plot(steps, [r["peak_vram_gb"] for r in rows], color="tab:orange")
    axes[1].set_ylabel("peak VRAM (GB)")
    axes[1].set_xlabel("step")
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{label}: throughput & memory")
    fig.savefig(os.path.join(outdir, "throughput_memory.png"), dpi=120)
    plt.close(fig)
    print(f"plots saved to {outdir} ({len(rows)} points)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--label", default="Small 5x")
    args = ap.parse_args()
    plot_run(args.metrics, args.outdir, args.label)
