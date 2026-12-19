import argparse
from pathlib import Path
from diffusion_decoding.decode import measure_speculative, measure_strategy
from diffusion_decoding.model import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="sentences")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    args = parser.parse_args()
    model, cfg = load_checkpoint(args.task, CHECKPOINT_DIR)
    L = cfg.seq_len
    seq_rate, _ = measure_strategy(model, "random", 1, args.n, L, args.seed)
    print(f"{args.task}, {args.n} samples, seed {args.seed}")
    print(f"sequential reference: invalid {seq_rate:.4f}, {L} waiting steps, {L} total runs")
    print(f"{'k':>3} {'invalid':>8} {'rounds':>7} {'tokens/round':>13} {'waiting steps':>14} {'total runs':>11}")
    for k in args.ks:
        rate, stats, _ = measure_speculative(model, k, args.n, L, args.seed)
        print(f"{k:>3} {rate:>8.4f} {stats['rounds']:>7.2f} {stats['tokens_per_round']:>13.2f} {stats['waits']:>14.2f} {stats['passes']:>11.2f}")

if __name__ == "__main__":
    main()
