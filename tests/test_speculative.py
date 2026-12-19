import math
import pytest
import torch
from scipy.stats import chisquare
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.decode import accept_or_resample, speculative_decode, measure_speculative, sequential_decode, measure_strategy
from diffusion_decoding.model import Config, DiffusionLM

class Fixed(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, ids):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 23)
        for pos, tok in enumerate(self.target):
            logits[:, pos, tok] = 50.0
        return logits

class Uniform(nn.Module):
    def forward(self, ids):
        return torch.zeros(ids.shape[0], ids.shape[1], 23)

def tiny_model():
    torch.manual_seed(0)
    return DiffusionLM(Config(seq_len=8, d_model=16, n_layers=1, n_heads=2, d_ff=32))

def test_rule_matches_target_distribution():
    p_draft = torch.tensor([0.5, 0.3, 0.2])
    p_verify = torch.tensor([0.2, 0.3, 0.5])
    n = 100_000
    g = torch.Generator().manual_seed(0)
    draft = torch.multinomial(p_draft, n, replacement=True, generator=g)
    token, accept = accept_or_resample(p_verify.repeat(n, 1), p_draft.repeat(n, 1), draft, g)
    counts = torch.bincount(token, minlength=3).tolist()
    expected = [x * n for x in (p_verify.double() / p_verify.double().sum()).tolist()]
    assert chisquare(counts, expected).pvalue > 0.001

def test_rule_second_distribution():
    p_draft = torch.tensor([0.1, 0.1, 0.8])
    p_verify = torch.tensor([0.6, 0.3, 0.1])
    n = 100_000
    g = torch.Generator().manual_seed(1)
    draft = torch.multinomial(p_draft, n, replacement=True, generator=g)
    token, _ = accept_or_resample(p_verify.repeat(n, 1), p_draft.repeat(n, 1), draft, g)
    counts = torch.bincount(token, minlength=3).tolist()
    expected = [x * n for x in (p_verify.double() / p_verify.double().sum()).tolist()]
    assert chisquare(counts, expected).pvalue > 0.001

def test_rule_equal_distributions_always_accept():
    p = torch.tensor([0.5, 0.3, 0.2])
    g = torch.Generator().manual_seed(0)
    draft = torch.multinomial(p, 1000, replacement=True, generator=g)
    token, accept = accept_or_resample(p.repeat(1000, 1), p.repeat(1000, 1), draft, g)
    assert accept.all()
    assert torch.equal(token, draft)

def test_rule_disjoint_always_resamples():
    p_draft = torch.tensor([1.0, 0.0, 0.0])
    p_verify = torch.tensor([0.0, 0.0, 1.0])
    g = torch.Generator().manual_seed(0)
    draft = torch.zeros(50, dtype=torch.long)
    token, accept = accept_or_resample(p_verify.repeat(50, 1), p_draft.repeat(50, 1), draft, g)
    assert not accept.any()
    assert (token == 2).all()

def test_rule_shapes_dtypes():
    p = torch.full((5, 23), 1 / 23)
    token, accept = accept_or_resample(p, p, torch.zeros(5, dtype=torch.long), torch.Generator().manual_seed(0))
    assert token.shape == (5,)
    assert token.dtype == torch.long
    assert accept.dtype == torch.bool

def test_shapes_no_mask_all_k():
    model = tiny_model()
    for k in [1, 2, 3, 4, 8]:
        out, rounds, waits, passes = speculative_decode(model, 10, 8, k, torch.Generator().manual_seed(0))
        assert out.shape == (10, 8)
        assert out.dtype == torch.long
        assert (out != data.MASK_ID).all()
        assert rounds.shape == waits.shape == passes.shape == (10,)

def test_k1_is_sequential_cost():
    out, rounds, waits, passes = speculative_decode(tiny_model(), 10, 8, 1, torch.Generator().manual_seed(0))
    assert (rounds == 8).all()
    assert (waits == 8).all()
    assert (passes == 8).all()

def test_certain_model_accepts_everything():
    target = data.encode("alice has royal flush beats two pair .")
    for k in [2, 3, 4, 8]:
        out, rounds, waits, passes = speculative_decode(Fixed(target), 5, 8, k, torch.Generator().manual_seed(0))
        assert (out == torch.tensor(target)).all()
        assert (rounds == math.ceil(8 / k)).all()
        assert (passes == 8).all()

def test_waits_count():
    out, rounds, waits, passes = speculative_decode(Uniform(), 3, 8, 4, torch.Generator().manual_seed(0))
    assert (rounds == 2).all()
    assert (waits == 4).all()
    out, rounds, waits, passes = speculative_decode(Uniform(), 3, 8, 3, torch.Generator().manual_seed(0))
    assert (rounds == 3).all()
    assert (waits == 6).all()

def test_bad_k_and_seeds():
    model = tiny_model()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        speculative_decode(model, 4, 8, 0, g)
    with pytest.raises(ValueError):
        speculative_decode(model, 4, 8, 9, g)
    a = speculative_decode(model, 20, 8, 4, torch.Generator().manual_seed(1))[0]
    b = speculative_decode(model, 20, 8, 4, torch.Generator().manual_seed(1))[0]
    c = speculative_decode(model, 20, 8, 4, torch.Generator().manual_seed(2))[0]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

def test_measure_speculative():
    target = data.encode("alice has royal flush beats two pair .")
    rate, stats, samples = measure_speculative(Fixed(target), 4, 50, 8, 0, batch_size=20)
    assert rate == 0.0
    assert samples.shape == (50, 8)
    assert stats["rounds"] == 2.0
    assert stats["tokens_per_round"] == 4.0
    assert set(stats.keys()) == {"rounds", "waits", "passes", "tokens_per_round"}
    with pytest.raises(ValueError):
        measure_speculative(Fixed(target), 4, 0, 8, 0)

def load_hands():
    from pathlib import Path
    from diffusion_decoding.model import load_checkpoint
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    if not (root / "hands.pt").exists():
        pytest.skip("no checkpoints")
    return load_checkpoint("hands", root)

def pair_frequencies(samples):
    counts = torch.zeros(23, 23)
    for a, b in samples.tolist():
        counts[a, b] += 1
    return counts / len(samples)

def test_trained_hands_matches_sequential_distribution():
    model, cfg = load_hands()
    n = 40_000
    spec = speculative_decode(model, n, 2, 2, torch.Generator().manual_seed(0))[0]
    seq = sequential_decode(model, n, 2, torch.Generator().manual_seed(1))
    diff = (pair_frequencies(spec) - pair_frequencies(seq)).abs().sum().item()
    assert diff < 0.05

def test_trained_hands_is_valid():
    model, cfg = load_hands()
    rate, stats, _ = measure_speculative(model, 2, 5000, 2, 0)
    assert rate < 0.02
    assert stats["tokens_per_round"] == 2.0
