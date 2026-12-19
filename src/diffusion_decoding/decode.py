import torch
from diffusion_decoding.data import MASK_ID, HAND_LEN, SENT_LEN, is_valid_hand, is_valid_sentence

def next_token_probs(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits = model(ids)
    logits[..., MASK_ID] = float("-inf")
    return logits.softmax(dim=-1)

def draw(probs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)

def parallel_decode(model, n: int, seq_len: int, generator: torch.Generator) -> torch.Tensor:
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    probs = next_token_probs(model, ids)
    flat = draw(probs.reshape(n * seq_len, -1), generator)
    return flat.reshape(n, seq_len)

def sequential_decode(model, n: int, seq_len: int, generator: torch.Generator) -> torch.Tensor:
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    order = torch.rand((n, seq_len), generator=generator).argsort(dim=1)
    rows = torch.arange(n)
    for step in range(seq_len):
        positions = order[:, step]
        probs = next_token_probs(model, ids)
        chosen = probs[rows, positions]
        ids[rows, positions] = draw(chosen, generator)
    return ids

def generate(model, mode: str, n: int, seq_len: int, generator: torch.Generator, batch_size: int = 1000) -> torch.Tensor:
    if mode == "parallel":
        decode_fn = parallel_decode
    elif mode == "sequential":
        decode_fn = sequential_decode
    else:
        raise ValueError
    if n <= 0 or batch_size <= 0:
        raise ValueError
    model.eval()
    chunks = []
    done = 0
    while done < n:
        size = min(batch_size, n - done)
        chunks.append(decode_fn(model, size, seq_len, generator))
        done += size
    return torch.cat(chunks)

def invalid_flags(samples: torch.Tensor) -> torch.Tensor:
    length = samples.shape[1]
    if length == HAND_LEN:
        check = is_valid_hand
    elif length == SENT_LEN:
        check = is_valid_sentence
    else:
        raise ValueError
    flags = [not check(row) for row in samples.tolist()]
    return torch.tensor(flags, dtype=torch.bool)

def measure_invalid(model, mode: str, n: int, seq_len: int, seed: int, batch_size: int = 1000) -> tuple[float, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    samples = generate(model, mode, n, seq_len, generator, batch_size)
    flags = invalid_flags(samples)
    return flags.float().mean().item(), samples

def kstep_decode(model, n: int, seq_len: int, k: int, generator: torch.Generator) -> torch.Tensor:
    if k < 1 or k > seq_len:
        raise ValueError
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    order = torch.rand((n, seq_len), generator=generator).argsort(dim=1)
    rows = torch.arange(n).unsqueeze(1)
    for start in range(0, seq_len, k):
        positions = order[:, start:start + k]
        probs = next_token_probs(model, ids)
        chosen = probs[rows, positions]
        width = positions.shape[1]
        drawn = draw(chosen.reshape(n * width, -1), generator)
        ids[rows, positions] = drawn.reshape(n, width)
    return ids

def generate_k(model, k: int, n: int, seq_len: int, generator: torch.Generator, batch_size: int = 1000) -> torch.Tensor:
    if n <= 0 or batch_size <= 0:
        raise ValueError
    model.eval()
    chunks = []
    done = 0
    while done < n:
        size = min(batch_size, n - done)
        chunks.append(kstep_decode(model, size, seq_len, k, generator))
        done += size
    return torch.cat(chunks)

def model_calls(seq_len: int, k: int) -> int:
    return (seq_len + k - 1) // k

def measure_k(model, k: int, n: int, seq_len: int, seed: int, batch_size: int = 1000) -> tuple[float, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    samples = generate_k(model, k, n, seq_len, generator, batch_size)
    flags = invalid_flags(samples)
    return flags.float().mean().item(), samples
