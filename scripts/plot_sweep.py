import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diffusion_decoding.summary import summarise

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

def draw_lines(ax, df: pd.DataFrame, task: str, methods: list[str]) -> None:
    for method in methods:
        table = summarise(df, task, method)
        ax.errorbar(table["model_calls"], table["mean"], yerr=table["std"], marker="o", capsize=3, label=method)
        for _, row in table.iterrows():
            ax.annotate(f"k={int(row['k'])}", (row["model_calls"], row["mean"]), textcoords="offset points", xytext=(6, -12))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="sentences")
    parser.add_argument("--methods", nargs="+", default=["random"])
    parser.add_argument("--theory", type=float, default=0.975)
    args = parser.parse_args()
    df = pd.read_csv(RESULTS_DIR / "results.csv")
    fig, ax = plt.subplots()
    draw_lines(ax, df, args.task, args.methods)
    ax.axhline(args.theory, linestyle="--", color="gray", label=f"independence theory {args.theory}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("decoding steps (model runs per sample)")
    ax.set_ylabel("invalid rate")
    ax.set_title(f"speed-quality trade-off: {args.task}")
    ax.legend()
    fig.savefig(RESULTS_DIR / "sweep.png", dpi=150)
    fig.savefig(RESULTS_DIR / "sweep.pdf")
    plt.close(fig)
    print(f"saved {RESULTS_DIR / 'sweep.png'} and {RESULTS_DIR / 'sweep.pdf'}")

if __name__ == "__main__":
    main()
