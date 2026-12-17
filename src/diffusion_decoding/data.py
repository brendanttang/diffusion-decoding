import torch

HANDS: list[tuple[str, str]] = [
    ("high", "card"),
    ("one", "pair"),
    ("two", "pair"),
    ("three", "kind"),
    ("plain", "straight"),
    ("plain", "flush"),
    ("full", "house"),
    ("four", "kind"),
    ("straight", "flush"),
    ("royal", "flush"),
]
NAMES: list[str] = ["alice", "bob", "carol", "dave"]
OTHER: list[str] = ["has", "beats", "loses", "."]

def _build_vocab() -> list[str]:
    vocab: list[str] = []
    for w1, w2 in HANDS:
        if w1 not in vocab:
            vocab.append(w1)
        if w2 not in vocab:
            vocab.append(w2)
    for w in NAMES:
        if w not in vocab:
            vocab.append(w)
    for w in OTHER:
        if w not in vocab:
            vocab.append(w)
    vocab.append("[MASK]")
    return vocab
VOCAB: list[str] = _build_vocab()

def _invert_list(l: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for i, w in enumerate(l):
        d[w] = i
    return d
STOI: dict[str, int] = _invert_list(VOCAB)

VOCAB_SIZE = len(VOCAB)
HAND_LEN = 2
SENT_LEN = 8
MASK_ID = STOI["[MASK]"]
