import random

import torch

from arith import STOI, accuracy, make_problem, max_train_digits  # noqa: F401  (STOI used by accuracy)
from model import Config, LoopedTransformer

CKPT_PATH = "arith_ckpt.pt"
digit_counts = (6, 8)            # both inside the training range
eval_loops = (1, 2, 4, 8, 16)
n = 200                          # problems per row


def carry_chain(a, b):
    """Longest distance a carry ripples: -1 = no carry, 0 = carry absorbed by the next column,
    k = carry passes through k columns whose digits sum to 9."""
    carry, run, best = 0, 0, -1
    while a or b:
        da, db = a % 10, b % 10
        if da + db >= 10:                 # this column generates a carry
            run, best = 0, max(best, 0)
        elif carry and da + db == 9:      # carry passes through this column
            run += 1
            best = max(best, run)
        carry = int(da + db + carry >= 10)
        a, b = a // 10, b // 10
    return best


def digit_pair(kind, top):
    lo = 1 if top else 0  # leading digits must be nonzero so both operands have exactly d digits
    while True:
        x, y = random.randint(lo, 9), random.randint(lo, 9)
        if ((kind == "gen" and x + y >= 10)
                or (kind == "prop" and x + y == 9)
                or (kind == "quiet" and x + y <= 8)):
            return x, y


def make_chain_problem(d, k):
    """Two d-digit numbers with exactly one carry that ripples through k columns (k = -1: no carry)."""
    kinds = ["quiet"] * d
    if k >= 0:
        start = random.randint(0, d - 1 - k)
        kinds[start] = "gen"
        for i in range(start + 1, start + k + 1):
            kinds[i] = "prop"
    a = b = 0
    for i, kind in enumerate(kinds):  # i = 0 is the least significant column
        x, y = digit_pair(kind, top=(i == d - 1))
        a += x * 10**i
        b += y * 10**i
    assert carry_chain(a, b) == k, (a, b, k)
    return f"{a}+{b}=", f"{a + b}\n"


def training_chain_rates(samples=100_000):
    counts = {}
    for _ in range(samples):
        prompt, _ = make_problem(random.randint(1, max_train_digits), random.randint(1, max_train_digits))
        a, b = map(int, prompt[:-1].split("+"))
        k = carry_chain(a, b)
        counts[k] = counts.get(k, 0) + 1
    print(f"Training distribution ({samples:,} samples): P(longest chain >= k)")
    for k in range(0, max_train_digits):
        p = sum(c for kk, c in counts.items() if kk >= k) / samples
        print(f"  k >= {k}: {p:.5f}")
    print()


def main():
    random.seed(0)
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    training_chain_rates()

    ckpt = torch.load(CKPT_PATH, map_location=device)
    model = LoopedTransformer(Config(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    for d in digit_counts:
        print(f"{d}-digit + {d}-digit, exact-match accuracy by carry chain length (n={n} per row)")
        print("chain | " + "  ".join(f"L{l:<4}" for l in eval_loops))
        for k in range(-1, d):
            problems = [make_chain_problem(d, k) for _ in range(n)]  # shared across depths
            accs = [accuracy(model, problems, l, device) for l in eval_loops]
            label = "none" if k < 0 else str(k)
            print(f"{label:>5} | " + "  ".join(f"{a:.3f}" for a in accs))
        print()


if __name__ == "__main__":
    main()
