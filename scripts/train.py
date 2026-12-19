import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from diffusion_decoding.model import Config, train, evaluate, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["hands", "sentences"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    return parser.parse_args()

def make_config(args):
    if args.task == "hands":
        cfg = Config(task="hands", seq_len=2, steps=2000)
    else:
        cfg = Config(task="sentences", seq_len=8, steps=4000)
    if args.steps is not None:
        cfg.steps = args.steps
    if args.seed is not None:
        cfg.seed = args.seed
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    return cfg

def write_csv(path, history):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "lr"])
        writer.writeheader()
        writer.writerows(history)

def plot_csv(csv_path, png_path, task):
    df = pd.read_csv(csv_path)
    plt.figure()
    plt.plot(df["step"], df["loss"])
    plt.xlabel("step")
    plt.ylabel("masked loss (mean over 50 steps)")
    plt.title(f"training loss: {task}")
    plt.savefig(png_path)
    plt.close()

def main():
    args = parse_args()
    cfg = make_config(args)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model, history = train(cfg)
    csv_path = RESULTS_DIR / f"loss_{cfg.task}.csv"
    png_path = RESULTS_DIR / f"loss_{cfg.task}.png"
    write_csv(csv_path, history)
    plot_csv(csv_path, png_path, cfg.task)
    save_checkpoint(model, cfg, cfg.task, CHECKPOINT_DIR)
    n_params = sum(p.numel() for p in model.parameters())
    final_loss = history[-1]["loss"]
    eval_loss = evaluate(model, cfg.task)
    print(f"{cfg.task}: {n_params} params, final train loss {final_loss:.2f}, eval loss {eval_loss:.2f}")

if __name__ == "__main__":
    main()
