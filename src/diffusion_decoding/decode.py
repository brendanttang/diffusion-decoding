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

def confidence_decode(model, n: int, seq_len: int, k: int, generator: torch.Generator) -> torch.Tensor:
    if k < 1 or k > seq_len:
        raise ValueError
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    rows = torch.arange(n).unsqueeze(1)
    for start in range(0, seq_len, k):
        probs = next_token_probs(model, ids)
        confidence = probs.max(dim=-1).values
        confidence = confidence.masked_fill(ids != MASK_ID, float("-inf"))
        width = min(k, seq_len - start)
        positions = confidence.topk(width, dim=1).indices
        chosen = probs[rows, positions]
        drawn = draw(chosen.reshape(n * width, -1), generator)
        ids[rows, positions] = drawn.reshape(n, width)
    return ids

def generate_strategy(model, strategy: str, k: int, n: int, seq_len: int, generator: torch.Generator, batch_size: int = 1000) -> torch.Tensor:
    if strategy == "random":
        decode_fn = kstep_decode
    elif strategy == "confidence":
        decode_fn = confidence_decode
    else:
        raise ValueError
    if n <= 0 or batch_size <= 0:
        raise ValueError
    model.eval()
    chunks = []
    done = 0
    while done < n:
        size = min(batch_size, n - done)
        chunks.append(decode_fn(model, size, seq_len, k, generator))
        done += size
    return torch.cat(chunks)

def measure_strategy(model, strategy: str, k: int, n: int, seq_len: int, seed: int, batch_size: int = 1000) -> tuple[float, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    samples = generate_strategy(model, strategy, k, n, seq_len, generator, batch_size)
    flags = invalid_flags(samples)
    return flags.float().mean().item(), samples

def threshold_decode(model, n: int, seq_len: int, tau: float, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    if tau < 0 or tau >= 1:
        raise ValueError
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    calls = torch.zeros(n)
    rows = torch.arange(n)
    while (ids == MASK_ID).any():
        blank = ids == MASK_ID
        active = blank.any(dim=1)
        probs = next_token_probs(model, ids)
        confidence = probs.max(dim=-1).values.masked_fill(~blank, float("-inf"))
        pick = confidence > tau
        pick[rows, confidence.argmax(dim=1)] = True
        pick = pick & blank
        tokens = draw(probs.reshape(n * seq_len, -1), generator).reshape(n, seq_len)
        ids = torch.where(pick, tokens, ids)
        calls += active.float()
    return ids, calls

def measure_threshold(model, tau: float, n: int, seq_len: int, seed: int, batch_size: int = 1000) -> tuple[float, float, torch.Tensor]:
    if n <= 0 or batch_size <= 0:
        raise ValueError
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    chunks = []
    call_chunks = []
    done = 0
    while done < n:
        size = min(batch_size, n - done)
        samples, calls = threshold_decode(model, size, seq_len, tau, generator)
        chunks.append(samples)
        call_chunks.append(calls)
        done += size
    samples = torch.cat(chunks)
    flags = invalid_flags(samples)
    return flags.float().mean().item(), torch.cat(call_chunks).mean().item(), samples

def accept_or_resample(p_verify: torch.Tensor, p_draft: torch.Tensor, draft: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(draft.shape[0])
    ratio = (p_verify[idx, draft] / p_draft[idx, draft].clamp(min=1e-12)).clamp(max=1.0)
    accept = torch.rand(draft.shape[0], generator=generator) < ratio
    residual = (p_verify - p_draft).clamp(min=0)
    total = residual.sum(dim=1, keepdim=True)
    residual = torch.where(total > 0, residual / total.clamp(min=1e-12), p_verify)
    resampled = draw(residual, generator)
    return torch.where(accept, draft, resampled), accept

def speculative_decode(model, n: int, seq_len: int, k: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if k < 1 or k > seq_len:
        raise ValueError
    ids = torch.full((n, seq_len), MASK_ID, dtype=torch.long)
    order = torch.rand((n, seq_len), generator=generator).argsort(dim=1)
    rows = torch.arange(n)
    done = torch.zeros(n, dtype=torch.long)
    rounds = torch.zeros(n)
    waits = torch.zeros(n)
    passes = torch.zeros(n)
    while (done < seq_len).any():
        active = done < seq_len
        width = (seq_len - done).clamp(max=k)
        p0 = next_token_probs(model, ids)
        pos = [order[rows, (done + i).clamp(max=seq_len - 1)] for i in range(k)]
        p_draft = [p0[rows, pos[i]] for i in range(k)]
        drafts = [draw(p_draft[i], generator) for i in range(k)]
        if k > 1:
            inputs = []
            cur = ids.clone()
            for i in range(1, k):
                exists = active & (i - 1 < width)
                cur = cur.clone()
                cur[rows[exists], pos[i - 1][exists]] = drafts[i - 1][exists]
                inputs.append(cur)
            p_all = next_token_probs(model, torch.cat(inputs)).reshape(k - 1, n, seq_len, -1)
        alive = active.clone()
        accepted = torch.zeros(n, dtype=torch.long)
        for i in range(k):
            valid = alive & (i < width)
            p_verify = p_draft[0] if i == 0 else p_all[i - 1][rows, pos[i]]
            token, ok = accept_or_resample(p_verify, p_draft[i], drafts[i], generator)
            ids[rows[valid], pos[i][valid]] = token[valid]
            accepted += valid.long()
            alive = valid & ok
        done += accepted
        rounds += active.float()
        waits += active.float() * (1 + (width > 1).float())
        passes += active.float() * width.float()
    return ids, rounds, waits, passes

def measure_speculative(model, k: int, n: int, seq_len: int, seed: int, batch_size: int = 1000) -> tuple[float, dict, torch.Tensor]:
    if n <= 0 or batch_size <= 0:
        raise ValueError
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    chunks = []
    stats = {"rounds": [], "waits": [], "passes": []}
    done = 0
    while done < n:
        size = min(batch_size, n - done)
        samples, rounds, waits, passes = speculative_decode(model, size, seq_len, k, generator)
        chunks.append(samples)
        stats["rounds"].append(rounds)
        stats["waits"].append(waits)
        stats["passes"].append(passes)
        done += size
    samples = torch.cat(chunks)
    flags = invalid_flags(samples)
    means = {name: torch.cat(parts).mean().item() for name, parts in stats.items()}
    means["tokens_per_round"] = seq_len / means["rounds"]
    return flags.float().mean().item(), means, samples
