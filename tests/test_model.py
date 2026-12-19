import json
from dataclasses import asdict
import pytest
import math
import warnings
import torch
import torch.nn.functional as F
from diffusion_decoding import data
from diffusion_decoding.model import Config, InputEmbedding, build_encoder, DiffusionLM, mask_tokens, masked_loss, cosine_lr, sample_batch, train, evaluate, save_checkpoint, load_checkpoint

def test_config_defaults():
    cfg = Config()
    assert cfg.task == "hands"
    assert cfg.seq_len == 2
    assert cfg.vocab_size == data.VOCAB_SIZE
    assert cfg.d_model == 64
    assert cfg.n_layers == 2
    assert cfg.n_heads == 4
    assert cfg.d_ff == 256
    assert cfg.batch_size == 256
    assert cfg.lr == 3e-3
    assert cfg.steps == 2000
    assert cfg.seed == 0
    assert cfg.log_every == 50

def test_config_bad_heads():
    with pytest.raises(ValueError):
        Config(d_model=64, n_heads=3)

def test_config_bad_task():
    with pytest.raises(ValueError):
        Config(task="poker")

def test_config_asdict():
    d = asdict(Config())
    assert isinstance(d, dict)
    assert len(d) == 12

def test_tiny_cfg(tiny_cfg):
    assert tiny_cfg.seq_len == 8
    assert tiny_cfg.d_model == 16
    assert tiny_cfg.n_layers == 1
    assert tiny_cfg.n_heads == 2
    assert tiny_cfg.d_ff == 32
    assert tiny_cfg.batch_size == 8
    assert tiny_cfg.steps == 10
    assert tiny_cfg.log_every == 5

def test_embedding_shape_dtype(tiny_cfg):
    emb = InputEmbedding(tiny_cfg)
    ids = torch.randint(0, data.VOCAB_SIZE, (5, 8))
    out = emb(ids)
    assert out.shape == (5, 8, 16)
    assert out.dtype == torch.float32

def test_embedding_position_matters(tiny_cfg):
    emb = InputEmbedding(tiny_cfg)
    ids = torch.full((1, 8), 5)
    out = emb(ids)
    assert not torch.equal(out[0, 0], out[0, 1])

def test_embedding_same_token_same_position(tiny_cfg):
    emb = InputEmbedding(tiny_cfg)
    a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    b = torch.tensor([[9, 2, 10, 11, 12, 13, 14, 15]])
    assert torch.equal(emb(a)[0, 1], emb(b)[0, 1])

def test_embedding_shorter_sequence(tiny_cfg):
    emb = InputEmbedding(tiny_cfg)
    out = emb(torch.tensor([[13, 9]]))
    assert out.shape == (1, 2, 16)

def test_embedding_too_long(tiny_cfg):
    emb = InputEmbedding(tiny_cfg)
    with pytest.raises(ValueError):
        emb(torch.zeros(1, 9, dtype=torch.long))

def test_encoder_shapes(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    assert enc(torch.randn(3, 8, 16)).shape == (3, 8, 16)
    assert enc(torch.randn(3, 2, 16)).shape == (3, 2, 16)

def test_encoder_param_count(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    D = tiny_cfg.d_model
    F = tiny_cfg.d_ff
    expected = tiny_cfg.n_layers * (4 * (D * D + D) + 2 * D * F + F + D + 4 * D)
    assert sum(p.numel() for p in enc.parameters()) == expected

def test_encoder_no_causal_mask(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    enc.eval()
    x = torch.randn(1, 8, 16)
    y = x.clone()
    y[:, -1] = torch.randn(16)
    with torch.no_grad():
        out_x = enc(x)
        out_y = enc(y)
    assert not torch.allclose(out_x[:, 0], out_y[:, 0])

def test_encoder_batch_first(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    enc.eval()
    x = torch.randn(4, 8, 16)
    with torch.no_grad():
        batch_out = enc(x)
        single_out = enc(x[0:1])
    assert torch.allclose(batch_out[0], single_out[0], atol=1e-5)

def test_encoder_permutation(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    enc.eval()
    x = torch.randn(2, 8, 16)
    perm = torch.randperm(8)
    with torch.no_grad():
        a = enc(x[:, perm])
        b = enc(x)[:, perm]
    assert torch.allclose(a, b, atol=1e-5)

def test_encoder_no_dropout(tiny_cfg):
    enc = build_encoder(tiny_cfg)
    enc.train()
    x = torch.randn(2, 8, 16)
    assert torch.equal(enc(x), enc(x))

def test_encoder_no_warning(tiny_cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        enc = build_encoder(tiny_cfg)
        enc(torch.randn(2, 8, 16))

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def test_lm_param_count_defaults():
    assert count_params(DiffusionLM(Config(seq_len=8))) == 103575
    assert count_params(DiffusionLM(Config(seq_len=2))) == 103191

def test_lm_param_count_tiny(tiny_cfg):
    D = tiny_cfg.d_model
    V = tiny_cfg.vocab_size
    Fd = tiny_cfg.d_ff
    emb = V * D + tiny_cfg.seq_len * D
    layers = tiny_cfg.n_layers * (4 * (D * D + D) + 2 * D * Fd + Fd + D + 4 * D)
    final_norm = 2 * D
    head = D * V + V
    assert count_params(DiffusionLM(tiny_cfg)) == emb + layers + final_norm + head

def test_lm_output_shape_dtype():
    model = DiffusionLM(Config(seq_len=8))
    out8 = model(torch.randint(0, 23, (4, 8)))
    out2 = model(torch.randint(0, 23, (4, 2)))
    assert out8.shape == (4, 8, 23)
    assert out2.shape == (4, 2, 23)
    assert out8.dtype == torch.float32

def test_lm_gradients_reach_everything(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    model(torch.randint(0, 23, (4, 8))).sum().backward()
    for p in model.parameters():
        assert p.grad is not None

def test_lm_initial_loss():
    torch.manual_seed(0)
    model = DiffusionLM(Config(seq_len=8))
    ids = torch.randint(0, 22, (256, 8))
    logits = model(ids)
    loss = F.cross_entropy(logits.reshape(-1, 23), ids.reshape(-1))
    assert abs(loss.item() - math.log(23)) < 0.5

def test_lm_same_seed_same_output(tiny_cfg):
    ids = torch.randint(0, 23, (4, 8))
    torch.manual_seed(0)
    a = DiffusionLM(tiny_cfg)(ids)
    torch.manual_seed(0)
    b = DiffusionLM(tiny_cfg)(ids)
    assert torch.equal(a, b)

def test_lm_train_eval_same(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    ids = torch.randint(0, 23, (4, 8))
    model.train()
    a = model(ids)
    model.eval()
    b = model(ids)
    assert torch.equal(a, b)

def test_mask_shapes_dtypes():
    ids = torch.randint(0, 22, (5, 8))
    noisy, mask = mask_tokens(ids, torch.Generator().manual_seed(0))
    assert noisy.shape == (5, 8)
    assert mask.shape == (5, 8)
    assert noisy.dtype == torch.long
    assert mask.dtype == torch.bool

def test_mask_noisy_matches():
    ids = torch.randint(0, 22, (50, 8))
    noisy, mask = mask_tokens(ids, torch.Generator().manual_seed(0))
    assert (noisy[mask] == data.MASK_ID).all()
    assert torch.equal(noisy[~mask], ids[~mask])

def test_mask_ids_unchanged():
    ids = torch.randint(0, 22, (50, 8))
    before = ids.clone()
    mask_tokens(ids, torch.Generator().manual_seed(0))
    assert torch.equal(ids, before)

def test_mask_seeds():
    ids = torch.randint(0, 22, (50, 8))
    n1, m1 = mask_tokens(ids, torch.Generator().manual_seed(1))
    n2, m2 = mask_tokens(ids, torch.Generator().manual_seed(1))
    n3, m3 = mask_tokens(ids, torch.Generator().manual_seed(2))
    assert torch.equal(n1, n2)
    assert torch.equal(m1, m2)
    assert not torch.equal(m1, m3)

def test_mask_fractions():
    ids = torch.randint(0, 22, (100_000, 8))
    noisy, mask = mask_tokens(ids, torch.Generator().manual_seed(0))
    none_hidden = (~mask).all(dim=1).float().mean().item()
    all_hidden = mask.all(dim=1).float().mean().item()
    overall = mask.float().mean().item()
    assert none_hidden == pytest.approx(1 / 9, abs=0.005)
    assert all_hidden == pytest.approx(1 / 9, abs=0.005)
    assert overall == pytest.approx(0.5, abs=0.01)

def test_loss_uniform():
    logits = torch.zeros(2, 8, 23)
    targets = torch.randint(0, 23, (2, 8))
    mask = torch.rand(2, 8) < 0.5
    mask[0, 0] = True
    assert masked_loss(logits, targets, mask).item() == pytest.approx(math.log(23))

def test_loss_by_hand():
    logits = torch.tensor([[[2.0, 0.0, 0.0]]])
    targets = torch.tensor([[0]])
    mask = torch.tensor([[True]])
    assert masked_loss(logits, targets, mask).item() == pytest.approx(math.log(1 + 2 * math.exp(-2)), abs=1e-3)

def test_loss_ignores_visible():
    logits = torch.randn(2, 4, 5)
    targets = torch.randint(0, 5, (2, 4))
    mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
    a = masked_loss(logits, targets, mask)
    other = logits.clone()
    other[~mask] = torch.randn(int((~mask).sum()), 5)
    b = masked_loss(other, targets, mask)
    assert torch.equal(a, b)

def test_loss_gradient_only_hidden():
    logits = torch.randn(2, 4, 5).requires_grad_()
    targets = torch.randint(0, 5, (2, 4))
    mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
    masked_loss(logits, targets, mask).backward()
    assert (logits.grad[~mask] == 0).all()
    assert (logits.grad[mask] != 0).any()

def test_loss_mean_over_positions():
    logits = torch.zeros(2, 3, 3)
    logits[0, 0] = torch.tensor([2.0, 0.0, 0.0])
    targets = torch.zeros(2, 3, dtype=torch.long)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    a = math.log(1 + 2 * math.exp(-2))
    b = math.log(3)
    assert masked_loss(logits, targets, mask).item() == pytest.approx((a + 3 * b) / 4)

def test_loss_empty_mask():
    logits = torch.randn(2, 4, 5).requires_grad_()
    targets = torch.randint(0, 5, (2, 4))
    mask = torch.zeros(2, 4, dtype=torch.bool)
    loss = masked_loss(logits, targets, mask)
    assert loss.item() == 0.0
    loss.backward()

def test_loss_is_scalar_tensor():
    logits = torch.randn(2, 4, 5)
    targets = torch.randint(0, 5, (2, 4))
    mask = torch.ones(2, 4, dtype=torch.bool)
    loss = masked_loss(logits, targets, mask)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0

def test_cosine_lr_start():
    assert cosine_lr(0, 1000, 3e-3) == pytest.approx(3e-3)

def test_cosine_lr_middle():
    assert cosine_lr(500, 1000, 3e-3) == pytest.approx(1.5e-3)

def test_cosine_lr_end():
    assert cosine_lr(1000, 1000, 3e-3) == pytest.approx(0, abs=1e-12)

def test_cosine_lr_decreasing_positive():
    previous = cosine_lr(0, 1000, 3e-3)
    for step in range(1, 1000):
        lr = cosine_lr(step, 1000, 3e-3)
        assert lr <= previous
        assert lr >= 0
        previous = lr

def test_cosine_lr_bad_input():
    with pytest.raises(ValueError):
        cosine_lr(-1, 1000, 3e-3)
    with pytest.raises(ValueError):
        cosine_lr(1001, 1000, 3e-3)
    with pytest.raises(ValueError):
        cosine_lr(0, 0, 3e-3)

def test_sample_batch_shapes():
    hands = sample_batch("hands", 100, torch.Generator().manual_seed(0))
    sentences = sample_batch("sentences", 100, torch.Generator().manual_seed(0))
    assert hands.shape == (100, 2)
    assert sentences.shape == (100, 8)
    assert hands.dtype == torch.long
    assert sentences.dtype == torch.long

def test_sample_batch_bad_task():
    with pytest.raises(ValueError):
        sample_batch("poker", 10, torch.Generator().manual_seed(0))

def test_sample_batch_valid():
    for task in ["hands", "sentences"]:
        batch = sample_batch(task, 1000, torch.Generator().manual_seed(0))
        assert data.invalid_rate(batch) == 0.0

def test_sample_batch_same_seed():
    for task in ["hands", "sentences"]:
        a = sample_batch(task, 100, torch.Generator().manual_seed(3))
        b = sample_batch(task, 100, torch.Generator().manual_seed(3))
        assert torch.equal(a, b)

def test_train_history(tiny_cfg):
    model, history = train(tiny_cfg)
    assert len(history) == 2
    for entry in history:
        assert set(entry.keys()) == {"step", "loss", "lr"}
        assert math.isfinite(entry["loss"])
    assert [entry["step"] for entry in history] == [5, 10]
    assert not model.training

def test_train_deterministic(tiny_cfg):
    model1, history1 = train(tiny_cfg)
    model2, history2 = train(tiny_cfg)
    state1 = model1.state_dict()
    state2 = model2.state_dict()
    for key in state1:
        assert torch.equal(state1[key], state2[key])
    assert history1 == history2

def test_train_weights_change(tiny_cfg):
    model, history = train(tiny_cfg)
    torch.manual_seed(tiny_cfg.seed)
    fresh = DiffusionLM(tiny_cfg)
    changed = False
    for key in fresh.state_dict():
        if not torch.equal(fresh.state_dict()[key], model.state_dict()[key]):
            changed = True
    assert changed

def test_train_overfit_tiny_batch():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = DiffusionLM(Config(seq_len=8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = data.sample_sentences(8, g)
    noisy, mask = mask_tokens(ids, g)
    for step in range(100):
        loss = masked_loss(model(noisy), ids, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05

def test_evaluate_float(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    assert isinstance(evaluate(model, "sentences", n=100), float)

def test_evaluate_same_seed(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    a = evaluate(model, "sentences", n=100, seed=5)
    b = evaluate(model, "sentences", n=100, seed=5)
    assert a == b

def test_evaluate_untrained_loss():
    torch.manual_seed(0)
    model = DiffusionLM(Config(seq_len=8))
    loss = evaluate(model, "sentences", n=1000)
    assert abs(loss - math.log(23)) < 0.5

def test_evaluate_restores_mode(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    model.train()
    evaluate(model, "sentences", n=100)
    assert model.training
    model.eval()
    evaluate(model, "sentences", n=100)
    assert not model.training

def test_evaluate_leaves_no_grad(tiny_cfg):
    model = DiffusionLM(tiny_cfg)
    evaluate(model, "sentences", n=100)
    for p in model.parameters():
        assert p.grad is None

def test_checkpoint_files(tiny_cfg, tmp_path):
    model = DiffusionLM(tiny_cfg)
    root = tmp_path / "ckpt"
    save_checkpoint(model, tiny_cfg, "demo", root)
    assert (root / "demo.pt").exists()
    assert (root / "demo.json").exists()
    with open(root / "demo.json") as f:
        assert json.load(f) == asdict(tiny_cfg)

def test_checkpoint_round_trip(tiny_cfg, tmp_path):
    model = DiffusionLM(tiny_cfg)
    model.eval()
    save_checkpoint(model, tiny_cfg, "demo", tmp_path)
    loaded, cfg = load_checkpoint("demo", tmp_path)
    ids = torch.randint(0, 23, (4, 8))
    assert not loaded.training
    assert cfg == tiny_cfg
    with torch.no_grad():
        assert torch.equal(model(ids), loaded(ids))
