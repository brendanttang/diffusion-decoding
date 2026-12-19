import pandas as pd
import pytest
import torch
from diffusion_decoding import data
from diffusion_decoding.decode import accept_or_resample
from diffusion_decoding.summary import summarise
from diffusion_decoding.theory import all_valid_sequences, data_marginals, conditional_table, acceptance_probability

def test_conditional_table_hands():
    valid = all_valid_sequences("hands")
    table = conditional_table(valid, 0, 1)
    assert table.shape == (23, 23)
    plain = data.STOI["plain"]
    assert table[plain, data.STOI["straight"]].item() == pytest.approx(0.5)
    assert table[plain, data.STOI["flush"]].item() == pytest.approx(0.5)
    assert table[data.STOI["royal"], data.STOI["flush"]].item() == pytest.approx(1.0)
    assert table[data.STOI["alice"]].sum().item() == 0.0

def test_conditional_rows_sum_to_one():
    valid = all_valid_sequences("hands")
    table = conditional_table(valid, 1, 0)
    for token in valid[:, 1].unique().tolist():
        assert table[token].sum().item() == pytest.approx(1.0)

def test_acceptance_by_hand():
    valid = all_valid_sequences("hands")
    forward = acceptance_probability(valid, 0, 1)
    backward = acceptance_probability(valid, 1, 0)
    assert forward == pytest.approx(0.24, abs=1e-6)
    assert backward == pytest.approx(0.24, abs=1e-6)
    assert forward == pytest.approx(1 - data.independent_invalid_rate(), abs=1e-6)

def test_acceptance_measured():
    valid = all_valid_sequences("hands")
    marginals = data_marginals(valid)
    cond = conditional_table(valid, 0, 1)
    n = 100_000
    g = torch.Generator().manual_seed(0)
    first = torch.multinomial(marginals[0], n, replacement=True, generator=g)
    draft = torch.multinomial(marginals[1], n, replacement=True, generator=g)
    p_draft = marginals[1].repeat(n, 1)
    p_verify = cond[first]
    token, accept = accept_or_resample(p_verify, p_draft, draft, g)
    assert accept.float().mean().item() == pytest.approx(0.24, abs=0.01)

def test_summarise_with_passes():
    rows = []
    for seed, rate in enumerate([0.01, 0.03]):
        rows.append({"task": "sentences", "method": "speculative", "k": 4, "seed": seed, "n": 100, "invalid_rate": rate, "model_calls": 4.5, "passes": 8.5})
    rows.append({"task": "sentences", "method": "random", "k": 4, "seed": 0, "n": 100, "invalid_rate": 0.6, "model_calls": 2.0, "passes": float("nan")})
    df = pd.DataFrame(rows)
    spec = summarise(df, "sentences", "speculative")
    assert spec["passes"].tolist() == [8.5]
    other = summarise(df, "sentences", "random")
    assert other["passes"].tolist() == [2.0]

def test_summarise_without_passes_column():
    df = pd.DataFrame([{"task": "sentences", "method": "random", "k": 2, "seed": 0, "n": 100, "invalid_rate": 0.2, "model_calls": 4}])
    assert list(summarise(df, "sentences", "random").columns) == ["k", "model_calls", "mean", "std"]
