import csv
from pathlib import Path
import torch
from diffusion_decoding.data import encode, STOI
from diffusion_decoding.model import load_checkpoint, evaluate

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

def get_probs(model, text):
    ids = torch.tensor([encode(text)])
    with torch.no_grad():
        logits = model(ids)
    return logits.softmax(dim=-1)[0]

def check_probs(label, row, expected, tol, other_max=None):
    print(label)
    ok = True
    for word, want in expected.items():
        got = row[STOI[word]].item()
        good = abs(got - want) <= tol
        if not good:
            ok = False
        print(f"  {word}: {got:.3f} (expected {want:.2f}) {'ok' if good else 'FAIL'}")
    if other_max is not None:
        biggest = 0.0
        for word, i in STOI.items():
            if word not in expected:
                biggest = max(biggest, row[i].item())
        good = biggest < other_max
        if not good:
            ok = False
        print(f"  largest other token: {biggest:.3f} (must be below {other_max}) {'ok' if good else 'FAIL'}")
    return ok

def check_total(label, row, words, minimum):
    total = 0.0
    for word in words:
        total += row[STOI[word]].item()
    good = total >= minimum
    print(f"{label}\n  total on {words}: {total:.3f} (at least {minimum}) {'ok' if good else 'FAIL'}")
    return good

def check_loss(task, model, reference):
    with open(RESULTS_DIR / f"loss_{task}.csv") as f:
        rows = list(csv.DictReader(f))
    final_train = float(rows[-1]["loss"])
    eval_loss = evaluate(model, task)
    near_reference = abs(final_train - reference) <= 0.1
    near_each_other = abs(final_train - eval_loss) <= 0.05
    print(f"{task} loss: final train {final_train:.3f}, eval {eval_loss:.3f}, reference {reference}")
    print(f"  train within 0.1 of reference: {'ok' if near_reference else 'FAIL'}")
    print(f"  eval within 0.05 of train: {'ok' if near_each_other else 'FAIL'}")
    return near_reference and near_each_other

def check_hands(model):
    results = []
    row = get_probs(model, "[MASK] [MASK]")
    first = {"high": 0.1, "one": 0.1, "two": 0.1, "three": 0.1, "plain": 0.2, "straight": 0.1, "full": 0.1, "four": 0.1, "royal": 0.1}
    second = {"card": 0.1, "pair": 0.2, "kind": 0.2, "straight": 0.1, "flush": 0.3, "house": 0.1}
    results.append(check_probs("fully masked, position 0", row[0], first, 0.03, 0.01))
    results.append(check_probs("fully masked, position 1", row[1], second, 0.03, 0.01))
    row = get_probs(model, "royal [MASK]")
    results.append(check_probs("royal [MASK], position 1", row[1], {"flush": 0.99}, 0.02))
    row = get_probs(model, "plain [MASK]")
    results.append(check_probs("plain [MASK], position 1", row[1], {"straight": 0.5, "flush": 0.5}, 0.05, 0.01))
    row = get_probs(model, "[MASK] flush")
    results.append(check_probs("[MASK] flush, position 0", row[0], {"plain": 1 / 3, "straight": 1 / 3, "royal": 1 / 3}, 0.05))
    row = get_probs(model, "[MASK] pair")
    results.append(check_probs("[MASK] pair, position 0", row[0], {"one": 0.5, "two": 0.5}, 0.05))
    return results

def check_sentences(model):
    results = []
    row = get_probs(model, "alice has royal flush [MASK] two pair .")
    results.append(check_probs("verb after royal flush vs two pair", row[4], {"beats": 0.99}, 0.02))
    row = get_probs(model, "bob has full house loses [MASK] [MASK] .")
    results.append(check_total("first word of the stronger hand", row[5], ["four", "straight", "royal"], 0.95))
    return results

def main():
    hands_model, _ = load_checkpoint("hands", CHECKPOINT_DIR)
    sentences_model, _ = load_checkpoint("sentences", CHECKPOINT_DIR)
    results = []
    results.append(check_loss("hands", hands_model, 1.41))
    results.append(check_loss("sentences", sentences_model, 0.89))
    results.extend(check_hands(hands_model))
    results.extend(check_sentences(sentences_model))
    print(f"{sum(results)} of {len(results)} checks passed")

if __name__ == "__main__":
    main()
