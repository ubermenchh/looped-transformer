import argparse

import torch
import torch.nn.functional as F

from model import Config, LoopedTransformer


@torch.no_grad()
def generate(model, idx, max_new_tokens, n_loops, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.max_seq_len:]  # stay within the RoPE cache
        logits = model(idx_cond, n_loops=n_loops)[:, -1, :] / temperature
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt.pt")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--loops", type=int, default=None, help="loop depth (default: max_loops)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}

    model = LoopedTransformer(Config(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt = "".join(c for c in args.prompt if c in stoi) or "\n"
    idx = torch.tensor([[stoi[c] for c in prompt]], device=device)
    out = generate(model, idx, args.tokens, args.loops, args.temperature, args.top_k)
    print("".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
