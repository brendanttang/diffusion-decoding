import argparse
from pathlib import Path
from diffusion_decoding.data import decode
from diffusion_decoding.decode import measure_invalid, invalid_flags
from diffusion_decoding.model import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / "checkpoints"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()
    for task in ["hands", "sentences"]:
        model, cfg = load_checkpoint(task, CHECKPOINT_DIR)
        for mode in ["sequential", "parallel"]:
            rate, samples = measure_invalid(model, mode, args.n, cfg.seq_len, args.seed)
            print(f"{task} {mode}: invalid {rate:.4f} ({round(rate * args.n)} of {args.n})")
            bad = samples[invalid_flags(samples)]
            for row in bad[: args.examples]:
                print(f"  invalid example: {decode(row)}")

if __name__ == "__main__":
    main()
