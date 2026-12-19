import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from diffusion_decoding.decode import measure_invalid
from diffusion_decoding.model import load_checkpoint
from diffusion_decoding.theory import all_valid_sequences, data_marginals, product_invalid_rate, model_marginals

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_PATH = ROOT / "results" / "results.csv"
KEY = ["task", "method", "k", "seed", "n"]

def wilson(invalid: int, n: int) -> tuple[float, float]:
    ci = binomtest(invalid, n).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low, ci.high

def inside(value: float, low: float, high: float) -> str:
    return "yes" if low <= value <= high else "no"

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
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    rows = []
    for task in ["hands", "sentences"]:
        model, cfg = load_checkpoint(task, CHECKPOINT_DIR)
        L = cfg.seq_len
        valid = all_valid_sequences(task)
        theory_data = product_invalid_rate(data_marginals(valid), valid)
        theory_model = product_invalid_rate(model_marginals(model, L), valid)
        print(f"\n{task}: theory from data {theory_data:.4f}, theory from model {theory_model:.4f}")
        print(f"{'seed':>4} {'mode':<11} {'rate':>7} {'95% interval':>17} {'data in':>8} {'model in':>9}")
        totals = {"parallel": [], "sequential": []}
        for seed in args.seeds:
            for mode in ["parallel", "sequential"]:
                rate, _ = measure_invalid(model, mode, args.n, L, seed)
                invalid = round(rate * args.n)
                low, high = wilson(invalid, args.n)
                totals[mode].append(rate)
                if mode == "parallel":
                    d_in, m_in = inside(theory_data, low, high), inside(theory_model, low, high)
                else:
                    d_in, m_in = "-", "-"
                print(f"{seed:>4} {mode:<11} {rate:>7.4f} {f'[{low:.4f}, {high:.4f}]':>17} {d_in:>8} {m_in:>9}")
                rows.append({
                    "task": task,
                    "method": mode,
                    "k": L if mode == "parallel" else 1,
                    "seed": seed,
                    "n": args.n,
                    "invalid_rate": rate,
                    "ci_low": low,
                    "ci_high": high,
                    "model_calls": 1 if mode == "parallel" else L,
                })
        for mode, values in totals.items():
            print(f"mean {mode}: {sum(values) / len(values):.4f}")
    save_rows(rows)
    print(f"\nsaved {len(rows)} rows to {RESULTS_PATH}")

if __name__ == "__main__":
    main()
