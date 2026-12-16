"""CS336 B2 training loop: bf16 autocast, AdamW+cosine, time-based checkpoints."""
from __future__ import annotations
import argparse, csv, json, os, random, re, time
from pathlib import Path
import numpy as np
import torch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW, get_cosine_lr
from cs336_basics.nn_utils import cross_entropy, clip_gradient
from tokenizer.bpe import BPETokenizer

def get_batch(data, batch_size, context_length, device):
    starts = torch.randint(len(data) - context_length, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i+context_length].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i+1:i+1+context_length].astype(np.int64)) for i in starts])
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--max-seconds', type=int, default=None, help='override run duration (for smoke test)')
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    run_dir = Path(cfg['run_dir']); run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir/'checkpoints'; log_dir = run_dir/'logs'
    ckpt_dir.mkdir(exist_ok=True); log_dir.mkdir(exist_ok=True)
    torch.manual_seed(cfg.get('seed', 1337)); np.random.seed(cfg.get('seed', 1337)); random.seed(cfg.get('seed', 1337))
    device = 'cuda'
    train_data = np.memmap(cfg['train_tokens'], dtype=np.int32, mode='r')
    val_data = np.memmap(cfg['val_tokens'], dtype=np.int32, mode='r')
    model = BasicsTransformerLM(
        vocab_size=cfg['vocab_size'], context_length=cfg['context_length'],
        d_model=cfg['d_model'], num_layers=cfg['num_layers'], num_heads=cfg['num_heads'],
        d_ff=cfg['d_ff'], rope_theta=cfg.get('rope_theta', 10000.0),
    ).to(device)
    opt = AdamW(model.parameters(), lr=cfg['lr'], betas=cfg.get('betas',[0.9,0.999]),
                eps=cfg.get('eps',1e-8), weight_decay=cfg.get('weight_decay',0.01))
    max_steps = cfg['max_steps']; warmup = cfg['warmup_steps']; min_lr = cfg['min_lr']
    bs, ctx = cfg['batch_size'], cfg['context_length']

    elapsed_offset = 0.0
    start_step, tokens_seen, t0 = 0, 0, time.monotonic()
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        start_step = ck['step'] + 1; tokens_seen = ck['tokens_seen']
        elapsed_offset = ck.get('elapsed_sec', 0.0)
        if not elapsed_offset:
            m = re.search(r'_t(\d+)s\.pt', str(args.resume))
            if m:
                elapsed_offset = float(m.group(1))
        rng_cpu = torch.load(args.resume, map_location='cpu', weights_only=False)['rng']
        torch.set_rng_state(rng_cpu['torch'].cpu() if hasattr(rng_cpu['torch'], 'cpu') else rng_cpu['torch']); np.random.set_state(rng_cpu['numpy'])
        random.setstate(ck['rng']['python'])
        print(f'resumed from step {start_step}')

    jsonl_path = log_dir/'metrics.jsonl'
    csv_path = log_dir/'train.csv'
    write_header = not csv_path.exists()
    fjson = open(jsonl_path, 'a', buffering=1)
    fcsv = open(csv_path, 'a', newline='')
    writer = csv.DictWriter(fcsv, fieldnames=['step','elapsed_sec','tokens_seen','train_loss','val_loss','lr','grad_norm','tok_per_sec','peak_vram_gb','flops','mfu'])
    if write_header: writer.writeheader()

    ckpt_times = set(cfg.get('checkpoint_seconds', [1800, 3600]))
    max_seconds = args.max_seconds or cfg.get('max_seconds', 3600)
    next_ckpt = min([t for t in sorted(ckpt_times) if t > elapsed_offset], default=max_seconds + 1)
    log_every = cfg.get('log_every', 50); val_every = cfg.get('val_every', 100)
    peak_flops = cfg.get('peak_flops', 38e12)

    @torch.no_grad()
    def evaluate():
        model.eval(); losses = []
        for _ in range(cfg.get('val_batches', 20)):
            xb, yb = get_batch(val_data, bs, ctx, device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(xb)
            losses.append(float(cross_entropy(out.float(), yb)))
        model.train()
        return float(np.mean(losses))

    model.train()
    for step in range(start_step, max_steps):
        elapsed = time.monotonic() - t0 + elapsed_offset
        if elapsed >= max_seconds:
            print('time limit reached'); break
        xb, yb = get_batch(train_data, bs, ctx, device)
        lr = get_cosine_lr(step, cfg['lr'], min_lr, warmup, cfg['cosine_cycle_steps'])
        for g in opt.param_groups: g['lr'] = lr
        torch.cuda.reset_peak_memory_stats()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(xb)
        loss = cross_entropy(out.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_gradient(list(model.parameters()), cfg.get('grad_clip', 1.0)); gn = torch.sqrt(sum((p.grad.detach().float()**2).sum() for p in model.parameters() if p.grad is not None))
        opt.step()
        tokens_seen += bs * ctx
        flops = 6 * cfg.get('param_count', sum(p.numel() for p in model.parameters())) * bs * ctx

        if step % log_every == 0 or step == start_step:
            torch.cuda.synchronize()
            now = time.monotonic() - t0 + elapsed_offset
            tok_s = tokens_seen / max(now, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated() / 2**30
            rec = dict(step=step, elapsed_sec=round(now,2), tokens_seen=tokens_seen,
                       train_loss=round(float(loss.detach()),4), val_loss=None, lr=round(lr,8),
                       grad_norm=round(float(gn),4),
                       tok_per_sec=round(tok_s,1), peak_vram_gb=round(peak_gb,3),
                       flops=int(flops), mfu=round(tok_s*6*sum(p.numel() for p in model.parameters())/peak_flops,4))
            if step % val_every == 0:
                rec['val_loss'] = round(evaluate(), 4)
            fjson.write(json.dumps(rec)+'\n'); fjson.flush(); os.fsync(fjson.fileno())
            writer.writerow(rec); fcsv.flush(); os.fsync(fcsv.fileno())
            if step % (log_every*10) == 0:
                print(f'step {step} loss {rec["train_loss"]} val {rec["val_loss"]} tok/s {int(tok_s)}', flush=True)

        elapsed = time.monotonic() - t0 + elapsed_offset
        if elapsed >= next_ckpt:
            ckpt_path = ckpt_dir/f'ckpt_step{step}_t{int(elapsed)}s.pt'
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=step,
                            tokens_seen=tokens_seen, elapsed_sec=elapsed, config=cfg,
                            rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())),
                       ckpt_path)
            json.dump(dict(step=step, elapsed_sec=elapsed, path=str(ckpt_path)), open(ckpt_dir/'latest.json','w'))
            print(f'saved checkpoint {ckpt_path}', flush=True)
            nxt = [t for t in ckpt_times if t > elapsed]
            next_ckpt = nxt[0] if nxt else max_seconds + 1

    fjson.close(); fcsv.close()
    print('training done')

if __name__ == '__main__':
    main()
