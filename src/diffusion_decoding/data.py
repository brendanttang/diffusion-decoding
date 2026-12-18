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
NAME_IDS = {STOI[n] for n in NAMES}
NAME_IDS_TENSOR = torch.tensor(
    [STOI[name] for name in NAMES],
    dtype=torch.long
)

def _tti() -> list[tuple[int, int]]:
    """text to id, from HANDS"""
    hand_ids: list[tuple[int, int]] = []
    for w1, w2 in HANDS:
        hand_ids.append((STOI[w1], STOI[w2]))
    return hand_ids
HAND_IDS: list[tuple[int, int]] = _tti()
HAND_RANK = {pair: i for i, pair in enumerate(HAND_IDS)} # invert HANDS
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
    ids = _ttl(ids)
    text: list[str] = []
    for i in ids:
        text.append(VOCAB[i])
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
        for row in batch:
            if not is_valid_sentence(row):
                invalid += 1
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

def is_valid_sentence(ids: list[int] | torch.Tensor) -> bool:
    text: list[int] = _ttl(ids)
    if len(text) == 8 and text[0] in NAME_IDS and text[1] == STOI["has"] and text[7] == STOI["."]:
        # grammar is correct
        h1 = tuple(text[2:4])
        h2 = tuple(text[5:7])
        if h1 not in HANDS_SET or h2 not in HANDS_SET:
            return False
        if h1 == h2:
            # hands are the same
            return False
        elif HAND_RANK[h1] > HAND_RANK[h2]:
            return True if text[4] == STOI["beats"] else False
        else:
            return True if text[4] == STOI["loses"] else False
    return False


def sample_sentences(n: int, generator: torch.Generator) -> torch.Tensor:
    h1_idx = torch.randint(0, len(HANDS), (n,), generator=generator)
    second_offset = torch.randint(0, len(HANDS) - 1, (n,), generator=generator)
    h2_idx = second_offset + (second_offset >= h1_idx).long()
    h1 = HANDS_TENSOR[h1_idx]
    h2 = HANDS_TENSOR[h2_idx]
    name_idx = torch.randint(0, len(NAMES), (n,), generator=generator)
    names = NAME_IDS_TENSOR[name_idx]
    verb_ids = torch.where(
        h1_idx > h2_idx,
        STOI["beats"],
        STOI["loses"]
    )
    has_ids = torch.full((n,), STOI["has"], dtype=torch.long)
    period_ids = torch.full((n,), STOI["."], dtype=torch.long)
    sentences = torch.stack([names, has_ids, h1[:, 0], h1[:, 1], verb_ids, h2[:, 0], h2[:, 1], period_ids], dim=1)
    return sentences
