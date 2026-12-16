"""Compare Small vs Medium runs: combined loss plot and summary table."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def ema(vals, alpha=0.1):
    out = []
    v = vals[0] if vals else 0.0
    for x in vals:
        v = alpha * x + (1 - alpha) * v
        out.append(v)
    return out


def summary(rows):
    if not rows:
        return {}
    last = rows[-1]
    return dict(
        steps=last["step"],
        tokens=last["tokens_seen"],
        train_loss=min(r["train_loss"] for r in rows if r.get("train_loss") is not None),
        val_loss=min((r["val_loss"] for r in rows if r.get("val_loss") is not None), default=None),
        tok_per_sec=round(sum(r["tok_per_sec"] for r in rows[-20:]) / min(len(rows), 20), 1),
        peak_vram=max(r["peak_vram_gb"] for r in rows),
        mfu=round(sum(r["mfu"] for r in rows[-20:]) / min(len(rows), 20), 4),
    )


def main():
    runs = {
        "Small 52.2M": ("runs/small_5x/logs/metrics.jsonl", "tab:blue"),
        "Medium 221.8M": ("runs/medium_5x/logs/metrics.jsonl", "tab:red"),
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    all_summary = {}
    for label, (path, color) in runs.items():
        if not os.path.exists(path):
            continue
        rows = load(path)
        all_summary[label] = summary(rows)
        x = [r["tokens_seen"] / 1e6 for r in rows]
        tr = [r["train_loss"] for r in rows if r.get("train_loss") is not None]
        va = [(r["tokens_seen"] / 1e6, r["val_loss"]) for r in rows if r.get("val_loss") is not None]
        ax.plot(x[:len(tr)], ema(tr), color=color, linestyle="-", alpha=0.55, label=label + " train")
        if va:
            ax.plot([v[0] for v in va], ema([v[1] for v in va]), color=color, linestyle="-", linewidth=2, label=label + " val")
    ax.set_xlabel("tokens seen (M)")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Small vs Medium: loss vs tokens (matched ~1h compute)")
    ax.legend()
    ax.grid(alpha=0.3)
    os.makedirs("runs/comparison", exist_ok=True)
    fig.savefig("runs/comparison/loss_small_vs_medium.png", dpi=120)
    plt.close(fig)
    print(json.dumps(all_summary, indent=2))
    with open("runs/comparison/summary.json", "w") as f:
        json.dump(all_summary, f, indent=2)


if __name__ == "__main__":
    main()
