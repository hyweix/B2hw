"""NVTX-annotated profiling target with self-attention internals (assignment 2.1.4e)."""
from __future__ import annotations
import argparse
import math
import torch
import torch.cuda.nvtx as nvtx
import torch.nn.functional as F
from einops import einsum

import cs336_basics.model as model_mod
from cs336_basics.nn_utils import softmax
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import clip_gradient

SIZES = {
    "small": dict(d_model=768, num_layers=12, num_heads=12, d_ff=3072),
    "medium": dict(d_model=1024, num_layers=24, num_heads=16, d_ff=4096),
}


def annotated_sdpa(Q, K, V, mask=None):
    with nvtx.range("scaled dot product attention"):
        d_k = K.shape[-1]
        with nvtx.range("computing attention scores"):
            attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
        if mask is not None:
            attention_scores = torch.where(mask, attention_scores, float("-inf"))
        with nvtx.range("computing softmax"):
            attention_weights = softmax(attention_scores, dim=-1)
        with nvtx.range("final matmul"):
            out = einsum(attention_weights, V, "... query key, ... key d_v -> ... query d_v")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()

    model_mod.scaled_dot_product_attention = annotated_sdpa
    torch.manual_seed(0)
    model = BasicsTransformerLM(
        vocab_size=args.vocab, context_length=args.seq,
        **SIZES[args.size], rope_theta=10000.0,
    ).cuda()
    opt = AdamW(model.parameters(), lr=1e-3)
    data = torch.randint(0, args.vocab, (args.batch, args.seq + 1), device="cuda")
    x, y = data[:, :-1], data[:, 1:]

    def step():
        nvtx.range_push("forward")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        nvtx.range_pop()
        nvtx.range_push("loss")
        loss = F.cross_entropy(logits.reshape(-1, args.vocab).float(), y.reshape(-1))
        nvtx.range_pop()
        nvtx.range_push("backward")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradient(list(model.parameters()), 1.0)
        nvtx.range_pop()
        nvtx.range_push("optimizer_step")
        opt.step()
        nvtx.range_pop()
        torch.cuda.synchronize()

    for _ in range(args.warmup):
        step()
    nvtx.range_push("profile_region")
    for _ in range(args.steps):
        step()
    nvtx.range_pop()
    torch.cuda.synchronize()
    print("peak GB:", round(torch.cuda.max_memory_allocated() / 2**30, 3), flush=True)


if __name__ == "__main__":
    main()
