"""Profile one training step of the Small model with torch.profiler."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy, clip_gradient


def trace_handler(prof, run_dir):
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)
    print(table)
    with open(os.path.join(run_dir, "traces", "profiler_table.txt"), "w") as f:
        f.write(table + "\n")
    prof.export_chrome_trace(os.path.join(run_dir, "traces", "trace.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    run_dir = cfg["run_dir"]
    os.makedirs(os.path.join(run_dir, "traces"), exist_ok=True)

    model = BasicsTransformerLM(
        vocab_size=cfg["vocab_size"], context_length=cfg["context_length"],
        d_model=cfg["d_model"], num_layers=cfg["num_layers"], num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"], rope_theta=cfg.get("rope_theta", 10000.0),
    ).cuda()
    ck = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(ck["model"])
    opt = AdamW(model.parameters(), lr=cfg["lr"])
    opt.load_state_dict(ck["optimizer"])

    data = np.memmap(cfg["train_tokens"], dtype=np.int32, mode="r")
    bs, ctx = cfg["batch_size"], cfg["context_length"]
    starts = torch.randint(len(data) - ctx, (bs,))
    x = torch.stack([torch.from_numpy(data[i:i + ctx].astype(np.int64)) for i in starts]).cuda()
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + ctx].astype(np.int64)) for i in starts]).cuda()

    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        loss = cross_entropy(out.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradient(list(model.parameters()), 1.0)
        opt.step()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    handler = lambda p: trace_handler(p, run_dir)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=handler,
        profile_memory=True,
        with_stack=True,
        record_shapes=True,  # required by export_memory_timeline in this torch build
    ) as prof:
        for _ in range(6):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            loss = cross_entropy(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_gradient(list(model.parameters()), 1.0)
            opt.step()
            prof.step()
    torch.cuda.synchronize()
    print("peak GB:", torch.cuda.max_memory_allocated() / 2 ** 30)
    prof.export_memory_timeline(os.path.join(run_dir, "traces", "memory_timeline.html"), device="cuda:0")


if __name__ == "__main__":
    main()
