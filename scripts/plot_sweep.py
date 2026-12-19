import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diffusion_decoding.summary import summarise

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
STYLES = {
    "random": ("tab:blue", "o"),
    "confidence": ("tab:orange", "s"),
    "threshold": ("tab:green", "^"),
    "speculative": ("tab:red", "D"),
}
LABELLED = {"random": [(6, 7)], "speculative": [(-8, -18), (-6, -32), (-8, -18)]}

def draw_lines(ax, df: pd.DataFrame, task: str, methods: list[str], xcol: str = "model_calls") -> None:
    for method in methods:
        table = summarise(df, task, method)
        x = table[xcol] if xcol in table.columns else table["model_calls"]
        color, marker = STYLES.get(method, ("tab:gray", "x"))
        ax.errorbar(x, table["mean"], yerr=table["std"], color=color, marker=marker, markersize=7, capsize=3, linewidth=1.5, label=method)
        if method in LABELLED:
            offsets = LABELLED[method]
            for j, (i, row) in enumerate(table.iterrows()):
                ax.annotate(f"k={int(row['k'])}", (x[i], row["mean"]), textcoords="offset points", xytext=offsets[j % len(offsets)], color=color, fontsize=9)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="sentences")
    parser.add_argument("--methods", nargs="+", default=["random"])
    parser.add_argument("--theory", type=float, default=0.975)
    args = parser.parse_args()
    df = pd.read_csv(RESULTS_DIR / "results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = [(axes[0], "model_calls", "model runs (waiting steps)", "waiting steps"), (axes[1], "passes", "total model runs", "total runs")]
    for ax, xcol, label, title in panels:
        draw_lines(ax, df, args.task, args.methods, xcol)
        ax.axhline(args.theory, linestyle="--", color="gray", label="independence theory")
        ax.set_xscale("log", base=2)
        ax.set_xlabel(label)
        ax.set_ylabel("invalid rate (log scale)")
        ax.set_title(f"{args.task}: {title}")
        ax.set_yscale("log")
        ax.set_ylim(0.003, 1.6)
        ax.margins(x=0.08)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sweep.png", dpi=150)
    fig.savefig(RESULTS_DIR / "sweep.pdf")
    plt.close(fig)
    print(f"saved {RESULTS_DIR / 'sweep.png'} and {RESULTS_DIR / 'sweep.pdf'}")

if __name__ == "__main__":
    main()
