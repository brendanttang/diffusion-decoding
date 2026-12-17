import torch

##############################
# CONSTANTS
##############################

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

def _invert_list(text: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for i, w in enumerate(text):
        d[w] = i
    return d
STOI: dict[str, int] = _invert_list(VOCAB)

def _tti() -> list[tuple[int, int]]:
    """text to id, from HANDS"""
    hand_ids: list[tuple[int, int]] = []
    for w1, w2 in HANDS:
        hand_ids.append((STOI[w1], STOI[w2]))
    return hand_ids
HAND_IDS: list[tuple[int, int]] = _tti()

VOCAB_SIZE = len(VOCAB)
HAND_LEN = 2
SENT_LEN = 8
MASK_ID = STOI["[MASK]"]

##############################
# HELPER FUNCTIONS
##############################
def _ttl(tensor) -> list[int]:
    """tensor to list"""
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.tolist()
    return tensor

##############################
# MAIN FUNCTIONS
##############################

def encode(text: str) -> list[int]:
    """encodes a sentence into a list of ids"""
    ids = text.split()
    for i in range(len(ids)):
        ids[i] = STOI[ids[i]]
    return ids

def decode(ids: list[int] | torch.Tensor) -> str:
    """decodes a list of ids into a sentence"""
    ids = _ttl(ids)
    for i in range(len(ids)):
        ids[i] = VOCAB[ids[i]]
    return " ".join(ids)

def is_valid_hand(ids: list[int] | torch.Tensor) -> bool:
    """checks if ids is a valid hand"""
    ids = _ttl(ids)
    if tuple(ids) in HAND_IDS:
        return True
    return False
