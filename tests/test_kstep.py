import math
import pytest
import torch
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.decode import kstep_decode, sequential_decode, generate_k, model_calls, measure_k
from diffusion_decoding.model import Config, DiffusionLM
from diffusion_decoding.theory import all_valid_sequences, data_marginals

class Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_counts = []

    def forward(self, ids):
        self.mask_counts.append((ids == data.MASK_ID).sum(dim=1).tolist())
        return torch.zeros(ids.shape[0], ids.shape[1], 23)

class Fixed(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, ids):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 23)
        for pos, tok in enumerate(self.target):
            logits[:, pos, tok] = 50.0
        return logits

class Marginal(nn.Module):
    def __init__(self, marginals):
        super().__init__()
        self.logits = torch.log(marginals + 1e-12)

    def forward(self, ids):
        return self.logits.unsqueeze(0).repeat(ids.shape[0], 1, 1)

def tiny_model():
    torch.manual_seed(0)
    return DiffusionLM(Config(seq_len=8, d_model=16, n_layers=1, n_heads=2, d_ff=32))

def test_shape_no_mask_all_k():
    model = tiny_model()
    for k in [1, 2, 3, 4, 5, 8]:
        out = kstep_decode(model, 10, 8, k, torch.Generator().manual_seed(0))
        assert out.shape == (10, 8)
        assert out.dtype == torch.long
        assert (out != data.MASK_ID).all()

def test_calls_per_k():
    for k in [1, 2, 3, 4, 8]:
        model = Recorder()
        kstep_decode(model, 4, 8, k, torch.Generator().manual_seed(0))
        assert len(model.mask_counts) == math.ceil(8 / k)

def test_masks_drop_by_k():
    model = Recorder()
    kstep_decode(model, 4, 8, 3, torch.Generator().manual_seed(0))
    assert [counts[0] for counts in model.mask_counts] == [8, 5, 2]
    for counts in model.mask_counts:
        assert len(set(counts)) == 1

def test_k1_equals_sequential():
    model = tiny_model()
    a = kstep_decode(model, 30, 8, 1, torch.Generator().manual_seed(4))
    b = sequential_decode(model, 30, 8, torch.Generator().manual_seed(4))
    assert torch.equal(a, b)

def test_fixed_target_every_k():
    target = data.encode("alice has royal flush beats two pair .")
    for k in [1, 2, 4, 8]:
        out = kstep_decode(Fixed(target), 5, 8, k, torch.Generator().manual_seed(0))
        assert (out == torch.tensor(target)).all()

def test_bad_k():
    model = tiny_model()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        kstep_decode(model, 4, 8, 0, g)
    with pytest.raises(ValueError):
        kstep_decode(model, 4, 8, 9, g)

def test_seeds():
    model = tiny_model()
    a = kstep_decode(model, 20, 8, 2, torch.Generator().manual_seed(1))
    b = kstep_decode(model, 20, 8, 2, torch.Generator().manual_seed(1))
    c = kstep_decode(model, 20, 8, 2, torch.Generator().manual_seed(2))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

def test_generate_k_chunks():
    model = Recorder()
    out = generate_k(model, 2, 25, 8, torch.Generator().manual_seed(0), batch_size=10)
    assert out.shape == (25, 8)
    assert len(model.mask_counts) == 3 * 4

def test_generate_k_bad_input():
    model = tiny_model()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        generate_k(model, 2, 0, 8, g)
    with pytest.raises(ValueError):
        generate_k(model, 2, 10, 8, g, batch_size=0)

def test_model_calls():
    assert [model_calls(8, k) for k in [1, 2, 3, 4, 8]] == [8, 4, 3, 2, 1]

def test_measure_k_perfect_and_bad():
    good = data.encode("alice has royal flush beats two pair .")
    bad = data.encode("alice has royal flush loses two pair .")
    rate, samples = measure_k(Fixed(good), 2, 50, 8, 0)
    assert rate == 0.0
    assert samples.shape == (50, 8)
    rate, _ = measure_k(Fixed(bad), 4, 50, 8, 0)
    assert rate == 1.0

def test_measure_k_matches_step_1_rate():
    model = tiny_model()
    rate, samples = measure_k(model, 4, 200, 8, 0)
    assert rate == pytest.approx(data.invalid_rate(samples))

def test_measure_k_same_seed():
    model = tiny_model()
    a, sa = measure_k(model, 2, 100, 8, 3)
    b, sb = measure_k(model, 2, 100, 8, 3)
    assert a == b
    assert torch.equal(sa, sb)

def test_input_blind_model_is_flat_in_k():
    valid = all_valid_sequences("sentences")
    model = Marginal(data_marginals(valid))
    rates = [measure_k(model, k, 4000, 8, 0)[0] for k in [1, 2, 4, 8]]
    for rate in rates:
        assert rate == pytest.approx(0.975, abs=0.02)

def test_trained_sentences_get_worse_with_k():
    from pathlib import Path
    from diffusion_decoding.model import load_checkpoint
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    if not (root / "sentences.pt").exists():
        pytest.skip("no checkpoints")
    model, cfg = load_checkpoint("sentences", root)
    rates = [measure_k(model, k, 1000, cfg.seq_len, 0)[0] for k in [1, 2, 4, 8]]
    assert rates[0] < 0.05
    assert rates[0] < rates[1] < rates[2] < rates[3]
    assert rates[3] > 0.9
