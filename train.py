import math
import os
import time
import urllib.request
from dataclasses import asdict

import torch
import torch.nn.functional as F

from model import Config, LoopedTransformer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "data/tinyshakespeare.txt"
CKPT_PATH = "ckpt.pt"

batch_size = 32
seq_len = 256
max_steps = 3000
warmup_steps = 200
lr_max, lr_min = 1e-3, 1e-4
weight_decay = 0.1
bptt_loops = 4
eval_every = 250
eval_iters = 20
eval_loops = (2, 4, 6)

def load_text():
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    with open(DATA_PATH, encoding="utf-8") as f:
        return f.read()


def lr_at(step):
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def compute_loss(model, x, y, n_loops=None, bptt_loops=None):
    logits = model(x, n_loops=n_loops, bptt_loops=bptt_loops)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


def main():
    torch.manual_seed(1337)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Char-level tokenizer: the vocab is every distinct character (~65)
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    def get_batch(split):
        d = splits[split]
        ix = torch.randint(len(d) - seq_len - 1, (batch_size,))
        x = torch.stack([d[i : i + seq_len] for i in ix])
        y = torch.stack([d[i + 1 : i + seq_len + 1] for i in ix])
        return x.to(device), y.to(device)

    # ~1M chars: a small model, or it just memorizes
    cfg = Config(
        vocab_size=len(chars),
        d_model=256,
        n_heads=4,
        d_ff=704,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=6,
        max_seq_len=seq_len,
        dropout=0.2,
    )
    model = LoopedTransformer(cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device: {device}")

    # Decay only matrices, not norm weights
    params = list(model.parameters())
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr_max, betas=(0.9, 0.95),
    )

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for loops in eval_loops:
            losses = [compute_loss(model, *get_batch("val"), n_loops=loops).item()
                      for _ in range(eval_iters)]
            out[loops] = sum(losses) / len(losses)
        model.train()
        return out

    best_val = float("inf")
    t0 = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            val = evaluate()
            val_str = "  ".join(f"L{k}={v:.3f}" for k, v in val.items())
            score = val[cfg.max_loops]
            saved = ""
            if score < best_val:
                best_val = score
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "chars": chars}, CKPT_PATH)
                saved = "  (saved)"
            print(f"step {step:5d} | val {val_str}{saved}")
            if step == max_steps:
                break

        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        n_loops = int(torch.randint(2, cfg.max_loops + 1, (1,)))
        x, y = get_batch("train")
        loss = compute_loss(model, x, y, n_loops=n_loops, bptt_loops=bptt_loops)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            dt = time.time() - t0
            tok_s = 50 * batch_size * seq_len / dt if step else 0
            print(f"step {step:5d} | loss {loss.item():.3f} | loops {n_loops} | lr {lr_at(step):.2e} | {tok_s:,.0f} tok/s")
            t0 = time.time()


if __name__ == "__main__":
    main()
