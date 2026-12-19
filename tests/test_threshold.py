import pandas as pd
import pytest
import torch
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.decode import threshold_decode, measure_threshold
from diffusion_decoding.model import Config, DiffusionLM
from diffusion_decoding.summary import summarise, error_reduction

class Uniform(nn.Module):
    def forward(self, ids):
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

def tiny_model():
    torch.manual_seed(0)
    return DiffusionLM(Config(seq_len=8, d_model=16, n_layers=1, n_heads=2, d_ff=32))

def test_certain_model_one_run():
    target = data.encode("alice has royal flush beats two pair .")
    out, calls = threshold_decode(Fixed(target), 5, 8, 0.9, torch.Generator().manual_seed(0))
    assert (out == torch.tensor(target)).all()
    assert (calls == 1).all()

def test_uniform_model_one_token_per_run():
    out, calls = threshold_decode(Uniform(), 5, 8, 0.5, torch.Generator().manual_seed(0))
    assert (calls == 8).all()
    assert (out != data.MASK_ID).all()

def test_tau_zero_one_run():
    out, calls = threshold_decode(Uniform(), 5, 8, 0.0, torch.Generator().manual_seed(0))
    assert (calls == 1).all()

def test_bad_tau():
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        threshold_decode(Uniform(), 5, 8, 1.0, g)
    with pytest.raises(ValueError):
        threshold_decode(Uniform(), 5, 8, -0.1, g)

def test_shapes_range_seeds():
    model = tiny_model()
    out, calls = threshold_decode(model, 20, 8, 0.3, torch.Generator().manual_seed(1))
    again, _ = threshold_decode(model, 20, 8, 0.3, torch.Generator().manual_seed(1))
    assert out.shape == (20, 8)
    assert calls.shape == (20,)
    assert (out != data.MASK_ID).all()
    assert (calls >= 1).all() and (calls <= 8).all()
    assert torch.equal(out, again)

def test_measure_threshold():
    target = data.encode("alice has royal flush beats two pair .")
    rate, mean_calls, samples = measure_threshold(Fixed(target), 0.5, 50, 8, 0, batch_size=20)
    assert rate == 0.0
    assert mean_calls == 1.0
    assert samples.shape == (50, 8)
    with pytest.raises(ValueError):
        measure_threshold(Fixed(target), 0.5, 0, 8, 0)

def test_trained_threshold_tradeoff():
    from pathlib import Path
    from diffusion_decoding.model import load_checkpoint
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    if not (root / "sentences.pt").exists():
        pytest.skip("no checkpoints")
    model, cfg = load_checkpoint("sentences", root)
    low_rate, low_calls, _ = measure_threshold(model, 0.3, 2000, cfg.seq_len, 0)
    high_rate, high_calls, _ = measure_threshold(model, 0.9, 2000, cfg.seq_len, 0)
    assert low_calls < high_calls
    assert low_rate > high_rate

def make_df():
    rows = []
    for method, rates in [("random", [0.5, 0.5]), ("confidence", [0.25, 0.25])]:
        for seed, rate in enumerate(rates):
            rows.append({"task": "sentences", "method": method, "k": 2, "seed": seed, "n": 100, "invalid_rate": rate, "model_calls": 4})
    rows.append({"task": "sentences", "method": "confidence", "k": 4, "seed": 0, "n": 100, "invalid_rate": 0.7, "model_calls": 2})
    return pd.DataFrame(rows)

def test_error_reduction():
    out = error_reduction(make_df(), "sentences", "confidence", "random")
    assert out["k"].tolist() == [2]
    assert out["reduction"].tolist() == pytest.approx([0.5])
    assert list(out.columns) == ["k", "method_mean", "baseline_mean", "reduction"]

def test_summarise_averages_calls():
    df = pd.DataFrame([
        {"task": "sentences", "method": "threshold", "k": 50, "seed": 0, "n": 100, "invalid_rate": 0.04, "model_calls": 5.5},
        {"task": "sentences", "method": "threshold", "k": 50, "seed": 1, "n": 100, "invalid_rate": 0.05, "model_calls": 6.5},
    ])
    out = summarise(df, "sentences", "threshold")
    assert out["model_calls"].tolist() == [6.0]
