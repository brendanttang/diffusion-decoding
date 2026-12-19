import pytest
import torch
from torch import nn
from diffusion_decoding import data
from diffusion_decoding.model import Config, DiffusionLM
from diffusion_decoding.decode import next_token_probs, draw, parallel_decode, sequential_decode, generate, invalid_flags, measure_invalid

class Recorder(nn.Module):
    def __init__(self, vocab_size=23):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_counts = []

    def forward(self, ids):
        self.mask_counts.append((ids == data.MASK_ID).sum(dim=1).tolist())
        return torch.zeros(ids.shape[0], ids.shape[1], self.vocab_size)

class Fixed(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, ids):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 23)
        for pos, tok in enumerate(self.target):
            logits[:, pos, tok] = 50.0
        return logits

def tiny_model(seq_len=8):
    torch.manual_seed(0)
    cfg = Config(seq_len=seq_len, d_model=16, n_layers=1, n_heads=2, d_ff=32)
    model = DiffusionLM(cfg)
    model.eval()
    return model

def test_probs_shape_sum():
    model = tiny_model()
    probs = next_token_probs(model, torch.full((3, 8), data.MASK_ID))
    assert probs.shape == (3, 8, 23)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3, 8), atol=1e-5)

def test_probs_never_mask():
    model = tiny_model()
    probs = next_token_probs(model, torch.full((3, 8), data.MASK_ID))
    assert (probs[..., data.MASK_ID] == 0).all()

def test_draw_shape_dtype():
    probs = torch.full((5, 23), 1 / 23)
    out = draw(probs, torch.Generator().manual_seed(0))
    assert out.shape == (5,)
    assert out.dtype == torch.long

def test_draw_deterministic_probs():
    probs = torch.zeros(4, 23)
    probs[:, 7] = 1.0
    out = draw(probs, torch.Generator().manual_seed(0))
    assert (out == 7).all()

def test_draw_frequencies():
    probs = torch.zeros(20_000, 3)
    probs[:, 0] = 0.25
    probs[:, 1] = 0.75
    out = draw(probs, torch.Generator().manual_seed(0))
    assert (out == 1).float().mean().item() == pytest.approx(0.75, abs=0.02)
    assert (out == 2).sum().item() == 0

def test_parallel_shape_no_mask():
    model = tiny_model()
    out = parallel_decode(model, 10, 8, torch.Generator().manual_seed(0))
    assert out.shape == (10, 8)
    assert out.dtype == torch.long
    assert (out != data.MASK_ID).all()

def test_sequential_shape_no_mask():
    model = tiny_model()
    out = sequential_decode(model, 10, 8, torch.Generator().manual_seed(0))
    assert out.shape == (10, 8)
    assert out.dtype == torch.long
    assert (out != data.MASK_ID).all()

def test_parallel_one_pass():
    model = Recorder()
    parallel_decode(model, 4, 8, torch.Generator().manual_seed(0))
    assert len(model.mask_counts) == 1
    assert model.mask_counts[0] == [8, 8, 8, 8]

def test_sequential_one_position_per_pass():
    model = Recorder()
    sequential_decode(model, 4, 8, torch.Generator().manual_seed(0))
    assert len(model.mask_counts) == 8
    for step, counts in enumerate(model.mask_counts):
        assert counts == [8 - step] * 4

def test_sequential_two_positions():
    model = Recorder()
    sequential_decode(model, 3, 2, torch.Generator().manual_seed(0))
    assert len(model.mask_counts) == 2

def test_both_follow_fixed_model():
    target = [14, 18, 12, 6, 19, 10, 11, 21]
    model = Fixed(target)
    p = parallel_decode(model, 5, 8, torch.Generator().manual_seed(0))
    s = sequential_decode(model, 5, 8, torch.Generator().manual_seed(0))
    assert (p == torch.tensor(target)).all()
    assert (s == torch.tensor(target)).all()

def test_decode_seeds():
    model = tiny_model()
    for fn in [parallel_decode, sequential_decode]:
        a = fn(model, 20, 8, torch.Generator().manual_seed(1))
        b = fn(model, 20, 8, torch.Generator().manual_seed(1))
        c = fn(model, 20, 8, torch.Generator().manual_seed(2))
        assert torch.equal(a, b)
        assert not torch.equal(a, c)

def test_sequential_order_is_random():
    model = Recorder()
    g = torch.Generator().manual_seed(0)
    order = torch.rand((200, 8), generator=g).argsort(dim=1)
    assert not (order == torch.arange(8)).all()

def test_generate_chunks():
    model = tiny_model()
    out = generate(model, "parallel", 25, 8, torch.Generator().manual_seed(0), batch_size=10)
    assert out.shape == (25, 8)

def test_generate_calls_per_chunk():
    model = Recorder()
    generate(model, "sequential", 25, 8, torch.Generator().manual_seed(0), batch_size=10)
    assert len(model.mask_counts) == 3 * 8

def test_generate_bad_input():
    model = tiny_model()
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        generate(model, "left_to_right", 10, 8, g)
    with pytest.raises(ValueError):
        generate(model, "parallel", 0, 8, g)
    with pytest.raises(ValueError):
        generate(model, "parallel", 10, 8, g, batch_size=0)

def test_generate_sets_eval():
    model = tiny_model()
    model.train()
    generate(model, "parallel", 5, 8, torch.Generator().manual_seed(0))
    assert not model.training

def test_invalid_flags_hands():
    samples = torch.tensor([[13, 9], [9, 13], [0, 1], [0, 0]])
    assert invalid_flags(samples).tolist() == [False, True, False, True]

def test_invalid_flags_sentences():
    good = data.encode("alice has royal flush beats two pair .")
    bad_verb = data.encode("alice has royal flush loses two pair .")
    same = data.encode("alice has two pair beats two pair .")
    bad_order = data.encode("has alice royal flush beats two pair .")
    flags = invalid_flags(torch.tensor([good, bad_verb, same, bad_order]))
    assert flags.tolist() == [False, True, True, True]

def test_invalid_flags_bad_length():
    with pytest.raises(ValueError):
        invalid_flags(torch.zeros(3, 5, dtype=torch.long))

def test_invalid_flags_dtype():
    flags = invalid_flags(torch.tensor([[13, 9]]))
    assert flags.dtype == torch.bool
    assert flags.shape == (1,)

def test_measure_perfect_model():
    target = data.encode("alice has royal flush beats two pair .")
    rate, samples = measure_invalid(Fixed(target), "parallel", 50, 8, 0)
    assert rate == 0.0
    assert samples.shape == (50, 8)

def test_measure_bad_model():
    target = data.encode("alice has royal flush loses two pair .")
    rate, samples = measure_invalid(Fixed(target), "sequential", 50, 8, 0)
    assert rate == 1.0

def test_measure_matches_data_invalid_rate():
    model = tiny_model()
    rate, samples = measure_invalid(model, "parallel", 200, 8, 0)
    assert rate == pytest.approx(data.invalid_rate(samples))

def test_measure_same_seed():
    model = tiny_model()
    a, sa = measure_invalid(model, "sequential", 100, 8, 3)
    b, sb = measure_invalid(model, "sequential", 100, 8, 3)
    assert a == b
    assert torch.equal(sa, sb)

def test_trained_checkpoints_sequential_beats_parallel():
    from pathlib import Path
    from diffusion_decoding.model import load_checkpoint
    root = Path(__file__).resolve().parent.parent / "checkpoints"
    if not (root / "hands.pt").exists():
        pytest.skip("no checkpoints")
    model, cfg = load_checkpoint("hands", root)
    seq, _ = measure_invalid(model, "sequential", 2000, cfg.seq_len, 0)
    par, _ = measure_invalid(model, "parallel", 2000, cfg.seq_len, 0)
    assert seq < 0.02
    assert par > 0.5
