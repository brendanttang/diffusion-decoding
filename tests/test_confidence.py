import math
import pytest
import torch
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.decode import confidence_decode, kstep_decode, generate_strategy, measure_strategy, measure_k
from diffusion_decoding.model import Config, DiffusionLM

class Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, ids):
        self.calls.append(ids.clone())
        return torch.zeros(ids.shape[0], ids.shape[1], 23)

class Graded(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.calls = []

    def forward(self, ids):
        self.calls.append(ids.clone())
        logits = torch.zeros(ids.shape[0], ids.shape[1], 23)
        for pos, tok in enumerate(self.target):
            logits[:, pos, tok] = float(pos + 1)
        return logits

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

def test_shape_no_mask_all_k():
    model = tiny_model()
    for k in [1, 2, 3, 4, 5, 8]:
        out = confidence_decode(model, 10, 8, k, torch.Generator().manual_seed(0))
        assert out.shape == (10, 8)
        assert out.dtype == torch.long
        assert (out != data.MASK_ID).all()

def test_calls_and_mask_counts():
    for k in [1, 2, 3, 4, 8]:
        model = Recorder()
        confidence_decode(model, 4, 8, k, torch.Generator().manual_seed(0))
        assert len(model.calls) == math.ceil(8 / k)
    model = Recorder()
    confidence_decode(model, 4, 8, 2, torch.Generator().manual_seed(0))
    counts = [(call == data.MASK_ID).sum(dim=1).tolist() for call in model.calls]
    assert counts == [[8] * 4, [6] * 4, [4] * 4, [2] * 4]

def test_picks_most_confident_first():
    target = data.encode("alice has royal flush beats two pair .")
    model = Graded(target)
    confidence_decode(model, 3, 8, 2, torch.Generator().manual_seed(0))
    second = model.calls[1]
    assert (second[:, 6:] != data.MASK_ID).all()
    assert (second[:, :6] == data.MASK_ID).all()
    third = model.calls[2]
    assert (third[:, 4:] != data.MASK_ID).all()
    assert (third[:, :4] == data.MASK_ID).all()

def test_filled_positions_never_change():
    target = data.encode("alice has royal flush beats two pair .")
    model = Graded(target)
    out = confidence_decode(model, 5, 8, 1, torch.Generator().manual_seed(0))
    last = model.calls[-1]
    filled = last != data.MASK_ID
    assert torch.equal(out[filled], last[filled])

def test_fixed_target_every_k():
    target = data.encode("alice has royal flush beats two pair .")
    for k in [1, 2, 4, 8]:
        out = confidence_decode(Fixed(target), 5, 8, k, torch.Generator().manual_seed(0))
        assert (out == torch.tensor(target)).all()

def test_bad_k():
    model = tiny_model()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        confidence_decode(model, 4, 8, 0, g)
    with pytest.raises(ValueError):
        confidence_decode(model, 4, 8, 9, g)

def test_seeds():
    model = tiny_model()
    a = confidence_decode(model, 20, 8, 2, torch.Generator().manual_seed(1))
    b = confidence_decode(model, 20, 8, 2, torch.Generator().manual_seed(1))
    c = confidence_decode(model, 20, 8, 2, torch.Generator().manual_seed(2))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

def test_generate_strategy_chunks_and_errors():
    model = Recorder()
    out = generate_strategy(model, "confidence", 2, 25, 8, torch.Generator().manual_seed(0), batch_size=10)
    assert out.shape == (25, 8)
    assert len(model.calls) == 3 * 4
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        generate_strategy(model, "greedy", 2, 10, 8, g)
    with pytest.raises(ValueError):
        generate_strategy(model, "random", 2, 0, 8, g)

def test_measure_strategy_random_equals_measure_k():
    model = tiny_model()
    a, sa = measure_strategy(model, "random", 2, 100, 8, 3)
    b, sb = measure_k(model, 2, 100, 8, 3)
    assert a == b
    assert torch.equal(sa, sb)

def test_measure_strategy_perfect_and_bad():
    good = data.encode("alice has royal flush beats two pair .")
    bad = data.encode("alice has royal flush loses two pair .")
    assert measure_strategy(Fixed(good), "confidence", 4, 50, 8, 0)[0] == 0.0
    assert measure_strategy(Fixed(bad), "confidence", 4, 50, 8, 0)[0] == 1.0

def test_trained_confidence_helps_at_k2():
    from pathlib import Path
    from diffusion_decoding.model import load_checkpoint
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    if not (root / "sentences.pt").exists():
        pytest.skip("no checkpoints")
    model, cfg = load_checkpoint("sentences", root)
    rand = measure_strategy(model, "random", 2, 2000, cfg.seq_len, 0)[0]
    conf = measure_strategy(model, "confidence", 2, 2000, cfg.seq_len, 0)[0]
    assert conf < rand
    assert measure_strategy(model, "confidence", 1, 2000, cfg.seq_len, 0)[0] < 0.05
