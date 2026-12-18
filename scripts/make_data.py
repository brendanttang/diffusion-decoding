import json
from pathlib import Path
import torch
from diffusion_decoding import data

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for ids in rows:
            f.write(json.dumps({"text": data.decode(ids), "ids": ids}) + "\n")

def count_lines(path):
    with open(path) as f:
        return len(f.readlines())

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "vocab.json", "w") as f:
        json.dump(data.STOI, f, indent=2)
    hands = data.sample_hands(10_000, torch.Generator().manual_seed(0))
    write_jsonl(DATA_DIR / "hands_test.jsonl", hands.tolist())
    sentences = data.sample_sentences(10_000, torch.Generator().manual_seed(1))
    write_jsonl(DATA_DIR / "sentences_test.jsonl", sentences.tolist())
    for name, batch in [("hands_test.jsonl", hands), ("sentences_test.jsonl", sentences)]:
        lines = count_lines(DATA_DIR / name)
        print(f"{name}: {lines} lines, invalid rate {data.invalid_rate(batch)}")

if __name__ == "__main__":
    main()
