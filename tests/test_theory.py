import pytest
import torch
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.decode import measure_invalid
from diffusion_decoding.model import Config, DiffusionLM
from diffusion_decoding.theory import all_valid_sequences, data_marginals, product_invalid_rate, model_marginals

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

def tiny_model(seq_len):
    torch.manual_seed(0)
    return DiffusionLM(Config(seq_len=seq_len, d_model=16, n_layers=1, n_heads=2, d_ff=32))

def test_valid_shapes():
    assert all_valid_sequences("hands").shape == (10, 2)
    assert all_valid_sequences("sentences").shape == (360, 8)

def test_valid_all_pass_checker():
    for task in ["hands", "sentences"]:
        assert data.invalid_rate(all_valid_sequences(task)) == 0.0

def test_valid_no_duplicates():
    for task in ["hands", "sentences"]:
        valid = all_valid_sequences(task)
        assert torch.unique(valid, dim=0).shape == valid.shape

def test_valid_contains_samples():
    valid = {tuple(r) for r in all_valid_sequences("sentences").tolist()}
    batch = data.sample_sentences(500, torch.Generator().manual_seed(0))
    for row in batch.tolist():
        assert tuple(row) in valid

def test_valid_bad_task():
    with pytest.raises(ValueError):
        all_valid_sequences("poker")

def test_marginals_shape_sum():
    m = data_marginals(all_valid_sequences("hands"))
    assert m.shape == (2, 23)
    assert torch.allclose(m.sum(dim=1), torch.ones(2))
    assert m[:, data.MASK_ID].sum().item() == 0

def test_marginals_hands_values():
    m = data_marginals(all_valid_sequences("hands"))
    assert m[0, data.STOI["plain"]].item() == pytest.approx(0.2)
    assert m[0, data.STOI["high"]].item() == pytest.approx(0.1)
    assert m[1, data.STOI["flush"]].item() == pytest.approx(0.3)

def test_marginals_sentences_values():
    m = data_marginals(all_valid_sequences("sentences"))
    assert m[1, data.STOI["has"]].item() == pytest.approx(1.0)
    assert m[7, data.STOI["."]].item() == pytest.approx(1.0)
    for name in data.NAMES:
        assert m[0, data.STOI[name]].item() == pytest.approx(0.25)

def test_rate_hands_matches_step_1():
    valid = all_valid_sequences("hands")
    rate = product_invalid_rate(data_marginals(valid), valid)
    assert rate == pytest.approx(0.76, abs=1e-6)
    assert rate == pytest.approx(data.independent_invalid_rate(), abs=1e-6)

def test_rate_sentences():
    valid = all_valid_sequences("sentences")
    rate = product_invalid_rate(data_marginals(valid), valid)
    assert rate == pytest.approx(0.975, abs=1e-3)

def test_rate_one_hot_valid():
    valid = all_valid_sequences("sentences")
    marginals = torch.zeros(8, 23)
    for pos, tok in enumerate(valid[0].tolist()):
        marginals[pos, tok] = 1.0
    assert product_invalid_rate(marginals, valid) == pytest.approx(0.0, abs=1e-6)

def test_rate_all_mass_on_unused_token():
    valid = all_valid_sequences("hands")
    marginals = torch.zeros(2, 23)
    marginals[:, data.STOI["alice"]] = 1.0
    assert product_invalid_rate(marginals, valid) == pytest.approx(1.0)

def test_rate_between_zero_and_one():
    valid = all_valid_sequences("sentences")
    marginals = torch.rand(8, 23)
    marginals = marginals / marginals.sum(dim=1, keepdim=True)
    assert 0.0 <= product_invalid_rate(marginals, valid) <= 1.0

def test_rate_is_float():
    valid = all_valid_sequences("hands")
    assert isinstance(product_invalid_rate(data_marginals(valid), valid), float)

def test_model_marginals_shapes():
    assert model_marginals(tiny_model(2), 2).shape == (2, 23)
    assert model_marginals(tiny_model(8), 8).shape == (8, 23)

def test_model_marginals_sum_and_mask():
    m = model_marginals(tiny_model(8), 8)
    assert torch.allclose(m.sum(dim=1), torch.ones(8), atol=1e-5)
    assert (m[:, data.MASK_ID] == 0).all()

def test_model_marginals_fixed():
    target = data.encode("alice has royal flush beats two pair .")
    m = model_marginals(Fixed(target), 8)
    for pos, tok in enumerate(target):
        assert m[pos, tok].item() == pytest.approx(1.0)

def test_end_to_end_fixed():
    valid = all_valid_sequences("sentences")
    good = data.encode("alice has royal flush beats two pair .")
    bad = data.encode("alice has royal flush loses two pair .")
    assert product_invalid_rate(model_marginals(Fixed(good), 8), valid) == pytest.approx(0.0, abs=1e-6)
    assert product_invalid_rate(model_marginals(Fixed(bad), 8), valid) == pytest.approx(1.0, abs=1e-6)
    rate, _ = measure_invalid(Fixed(good), "parallel", 100, 8, 0)
    assert rate == 0.0

def test_parallel_and_sequential_match_when_model_ignores_input():
    valid = all_valid_sequences("hands")
    model = Marginal(data_marginals(valid))
    par, _ = measure_invalid(model, "parallel", 20_000, 2, 0)
    seq, _ = measure_invalid(model, "sequential", 20_000, 2, 0)
    assert par == pytest.approx(0.76, abs=0.02)
    assert seq == pytest.approx(0.76, abs=0.02)
