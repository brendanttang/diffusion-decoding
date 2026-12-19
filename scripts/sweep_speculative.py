import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from diffusion_decoding.decode import measure_speculative
from diffusion_decoding.model import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_PATH = ROOT / "results" / "results.csv"
KEY = ["task", "method", "k", "seed", "n"]

def wilson(invalid: int, n: int) -> tuple[float, float]:
    ci = binomtest(invalid, n).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low, ci.high

def save_rows(rows: list[dict]) -> None:
    new = pd.DataFrame(rows)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_PATH.exists():
        old = pd.read_csv(RESULTS_PATH)
        merged = pd.concat([old, new]).drop_duplicates(subset=KEY, keep="last")
    else:
        merged = new
    merged.to_csv(RESULTS_PATH, index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="sentences")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    model, cfg = load_checkpoint(args.task, CHECKPOINT_DIR)
    L = cfg.seq_len
    rows = []
    print(f"{args.task}, {args.n} samples per setting, speculative")
    print(f"{'k':>3} {'mean':>8} {'std':>8} {'tokens/round':>13} {'waiting':>8} {'total runs':>11}  per seed")
    for k in args.ks:
        rates = []
        all_stats = []
        for seed in args.seeds:
            rate, stats, _ = measure_speculative(model, k, args.n, L, seed)
            invalid = round(rate * args.n)
            low, high = wilson(invalid, args.n)
            rates.append(rate)
            all_stats.append(stats)
            rows.append({
                "task": args.task,
                "method": "speculative",
                "k": k,
                "seed": seed,
                "n": args.n,
                "invalid_rate": rate,
                "ci_low": low,
                "ci_high": high,
                "model_calls": stats["waits"],
                "passes": stats["passes"],
                "tokens_per_round": stats["tokens_per_round"],
            })
        series = pd.Series(rates)
        mean_of = lambda name: sum(s[name] for s in all_stats) / len(all_stats)
        per_seed = " ".join(f"{r:.4f}" for r in rates)
        print(f"{k:>3} {series.mean():>8.4f} {series.std():>8.4f} {mean_of('tokens_per_round'):>13.2f} {mean_of('waits'):>8.2f} {mean_of('passes'):>11.2f}  {per_seed}")
    save_rows(rows)
    print(f"saved {len(rows)} rows to {RESULTS_PATH}")

if __name__ == "__main__":
    main()
