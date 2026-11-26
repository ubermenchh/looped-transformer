import math
import random
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from model import Config, LoopedTransformer

# Vocab: digits, '+', '=', '\n' (end of answer), and a pad token
VOCAB = list("0123456789+=\n") + ["<pad>"]
STOI = {c: i for i, c in enumerate(VOCAB[:-1])}
PAD = len(VOCAB) - 1
CKPT_PATH = "arith_ckpt.pt"

# Task
max_train_digits = 8
eval_digits = (2, 4, 6, 8, 10)  # 10 is longer than anything seen in training
eval_loops = (1, 2, 4, 8, 16)   # 16 is deeper than anything seen in training
eval_n = 200                    # problems per digit count

# Training
batch_size = 128
max_steps = 10000
warmup_steps = 300
lr_max, lr_min = 1e-3, 1e-4
weight_decay = 0.1
bptt_loops = 4
eval_every = 1000
log_every = 100


def rand_num(d):
    return random.randint(10 ** (d - 1) if d > 1 else 0, 10**d - 1)


def make_problem(da, db):
    a, b = rand_num(da), rand_num(db)
    return f"{a}+{b}=", f"{a + b}\n"


def train_batch(device):
    seqs, ans_starts = [], []
    for _ in range(batch_size):
        prompt, ans = make_problem(random.randint(1, max_train_digits), random.randint(1, max_train_digits))
        seqs.append([STOI[c] for c in prompt + ans])
        ans_starts.append(len(prompt))

    T = max(map(len, seqs)) - 1
    x = torch.full((batch_size, T), PAD, dtype=torch.long)
    y = torch.full((batch_size, T), -100, dtype=torch.long)  # -100 = ignored by cross_entropy
    for i, (s, a) in enumerate(zip(seqs, ans_starts)):
        s = torch.tensor(s)
        x[i, : len(s) - 1] = s[:-1]
        y[i, a - 1 : len(s) - 1] = s[a:]  # loss only on answer tokens
    return x.to(device), y.to(device)


@torch.no_grad()
def accuracy(model, problems, n_loops, device):
    """Greedy-decode answers; all prompts in `problems` have the same length."""
    idx = torch.tensor([[STOI[c] for c in p] for p, _ in problems], device=device)
    prompt_len = idx.size(1)
    max_ans_len = max(len(a) for _, a in problems)
    for _ in range(max_ans_len):
        logits = model(idx, n_loops=n_loops)[:, -1]
        idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)
    correct = 0
    for row, (_, ans) in zip(idx[:, prompt_len:].tolist(), problems):
        correct += "".join(VOCAB[t] for t in row)[: len(ans)] == ans
    return correct / len(problems)


def eval_table(model, device):
    model.eval()
    rng_state = random.getstate()
    random.seed(0)  # same problems every eval, so tables are comparable over time
    lines = ["digits | " + "  ".join(f"L{l:<4}" for l in eval_loops)]
    for d in eval_digits:
        problems = [make_problem(d, d) for _ in range(eval_n)]  # shared across depths
        accs = [accuracy(model, problems, l, device) for l in eval_loops]
        lines.append(f"{d:6d} | " + "  ".join(f"{a:.3f}" for a in accs))
    random.setstate(rng_state)
    model.train()
    return "\n".join(lines)


def lr_at(step):
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


def main():
    random.seed(1337)
    torch.manual_seed(1337)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    longest = 2 * max(eval_digits) + 2 + max(eval_digits) + 2  # prompt + answer + '\n'
    cfg = Config(
        vocab_size=len(VOCAB),
        d_model=256,
        n_heads=4,
        d_ff=704,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=8,
        max_seq_len=64,
        dropout=0.0,  # infinite fresh data, no need
    )
    assert longest <= cfg.max_seq_len
    model = LoopedTransformer(cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device: {device}")

    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=lr_max, betas=(0.9, 0.95),
    )

    t0 = time.time()
    for step in range(max_steps + 1):
        if step % eval_every == 0:
            print(f"\nstep {step} exact-match accuracy\n{eval_table(model, device)}\n")
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, CKPT_PATH)
            if step == max_steps:
                break
            t0 = time.time()  # don't count eval time in throughput

        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        n_loops = random.randint(1, cfg.max_loops)
        x, y = train_batch(device)
        logits = model(x, n_loops=n_loops, bptt_loops=bptt_loops)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0 and step % eval_every != 0:
            dt = time.time() - t0
            print(f"step {step:5d} | loss {loss.item():.4f} | loops {n_loops} | lr {lr_at(step):.2e} | {log_every / dt:.1f} it/s")
            t0 = time.time()


if __name__ == "__main__":
    main()
