import pytest
from diffusion_decoding.model import Config

def make_tiny_cfg():
    return Config(seq_len=8, d_model=16, n_layers=1, n_heads=2, d_ff=32, batch_size=8, steps=10, log_every=5)

tiny_cfg = pytest.fixture(make_tiny_cfg)
