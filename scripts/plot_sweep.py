import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diffusion_decoding.summary import summarise

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

def draw_lines(ax, df: pd.DataFrame, task: str, methods: list[str], xcol: str = "model_calls") -> None:
    for method in methods:
        table = summarise(df, task, method)
        x = table[xcol] if xcol in table.columns else table["model_calls"]
        ax.errorbar(x, table["mean"], yerr=table["std"], marker="o", capsize=3, label=method)
        for i, row in table.iterrows():
            text = f"tau={row['k'] / 100:.1f}" if method == "threshold" else f"k={int(row['k'])}"
            ax.annotate(text, (x[i], row["mean"]), textcoords="offset points", xytext=(6, -12))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="sentences")
    parser.add_argument("--methods", nargs="+", default=["random"])
    parser.add_argument("--theory", type=float, default=0.975)
    args = parser.parse_args()
    df = pd.read_csv(RESULTS_DIR / "results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, xcol, label in [(axes[0], "model_calls", "waiting steps per sample"), (axes[1], "passes", "total model runs per sample")]:
        draw_lines(ax, df, args.task, args.methods, xcol)
        ax.axhline(args.theory, linestyle="--", color="gray", label=f"independence theory {args.theory}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(label)
        ax.set_ylabel("invalid rate")
        ax.set_title(f"{args.task}: invalid rate against {label}")
        ax.legend(loc="center right")
    fig.savefig(RESULTS_DIR / "sweep.png", dpi=150)
    fig.savefig(RESULTS_DIR / "sweep.pdf")
    plt.close(fig)
    print(f"saved {RESULTS_DIR / 'sweep.png'} and {RESULTS_DIR / 'sweep.pdf'}")

if __name__ == "__main__":
    main()
