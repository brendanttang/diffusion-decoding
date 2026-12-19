import torch
from diffusion_decoding.data import HAND_IDS, HAND_RANK, NAMES, STOI, VOCAB_SIZE, MASK_ID
from diffusion_decoding.decode import next_token_probs

def all_valid_sequences(task: str) -> torch.Tensor:
    if task == "hands":
        return torch.tensor(HAND_IDS, dtype=torch.long)
    if task == "sentences":
        rows = []
        for name in NAMES:
            for h1 in HAND_IDS:
                for h2 in HAND_IDS:
                    if h1 == h2:
                        continue
                    verb = "beats" if HAND_RANK[h1] > HAND_RANK[h2] else "loses"
                    rows.append([STOI[name], STOI["has"], h1[0], h1[1], STOI[verb], h2[0], h2[1], STOI["."]])
        return torch.tensor(rows, dtype=torch.long)
    raise ValueError

def data_marginals(valid: torch.Tensor) -> torch.Tensor:
    K, L = valid.shape
    counts = torch.zeros(L, VOCAB_SIZE)
    for pos in range(L):
        counts[pos] = torch.bincount(valid[:, pos], minlength=VOCAB_SIZE).float()
    return counts / K

def product_invalid_rate(marginals: torch.Tensor, valid: torch.Tensor) -> float:
    L = valid.shape[1]
    picked = marginals[torch.arange(L), valid]
    return 1 - picked.prod(dim=1).sum().item()

def model_marginals(model, seq_len: int) -> torch.Tensor:
    model.eval()
    ids = torch.full((1, seq_len), MASK_ID, dtype=torch.long)
    return next_token_probs(model, ids)[0]

def conditional_table(valid: torch.Tensor, given: int, target: int) -> torch.Tensor:
    table = torch.zeros(VOCAB_SIZE, VOCAB_SIZE)
    for g, t in zip(valid[:, given].tolist(), valid[:, target].tolist()):
        table[g, t] += 1
    totals = table.sum(dim=1, keepdim=True)
    return table / totals.clamp(min=1)

def acceptance_probability(valid: torch.Tensor, first: int, second: int) -> float:
    marginals = data_marginals(valid)
    cond = conditional_table(valid, first, second)
    overlap = torch.minimum(cond, marginals[second].unsqueeze(0)).sum(dim=1)
    return (marginals[first] * overlap).sum().item()
