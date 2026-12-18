import torch
from collections import Counter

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
HANDS_SET: set[tuple[int, int]] = set(HAND_IDS) # faster lookup

def _itt() -> torch.Tensor:
    """id to tensor, from HAND_IDS"""
    hands_tensor = torch.tensor(HAND_IDS, dtype=torch.long)
    return hands_tensor
HANDS_TENSOR: torch.Tensor = _itt()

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
    text: str = _ttl(ids)
    for i in range(len(text)):
        text[i] = VOCAB[text[i]]
    return " ".join(text)

def is_valid_hand(ids: list[int] | torch.Tensor) -> bool:
    """checks if ids is a valid hand"""
    ids = _ttl(ids)
    if tuple(ids) in HANDS_SET:
        return True
    return False

def sample_hands(n: int, generator: torch.Generator) -> torch.Tensor:
    """samples n random hands"""
    indices = torch.randint(0, 10, (n,), generator=generator)
    return HANDS_TENSOR[indices]

def invalid_rate(batch: torch.Tensor) -> float:
    invalid = 0
    batch = batch.tolist()
    if len(batch[0]) == 2:
        for row in batch:
            if not is_valid_hand(row):
                invalid += 1
    elif len(batch[0]) == 8:
        # todo
        pass
    else:
        raise ValueError
    return invalid / len(batch)

def independent_invalid_rate() -> float:
    c0 = Counter(h[0] for h in HANDS)
    c1 = Counter(h[1] for h in HANDS)
    valid = 0
    for hand in HANDS:
        valid += c0[hand[0]] * c1[hand[1]] / len(HANDS) ** 2
    return 1 - valid
