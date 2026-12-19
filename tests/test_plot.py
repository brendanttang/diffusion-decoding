import pandas as pd
import pytest
from diffusion_decoding.summary import summarise

def make_df():
    rows = []
    for k, calls, rates in [(1, 8, [0.01, 0.02, 0.03]), (2, 4, [0.20, 0.30, 0.25])]:
        for seed, rate in enumerate(rates):
            rows.append({"task": "sentences", "method": "random", "k": k, "seed": seed, "n": 100, "invalid_rate": rate, "model_calls": calls})
    rows.append({"task": "sentences", "method": "other", "k": 1, "seed": 0, "n": 100, "invalid_rate": 0.9, "model_calls": 8})
    rows.append({"task": "hands", "method": "random", "k": 1, "seed": 0, "n": 100, "invalid_rate": 0.9, "model_calls": 2})
    return pd.DataFrame(rows)

def test_summarise_columns_and_order():
    out = summarise(make_df(), "sentences", "random")
    assert list(out.columns) == ["k", "model_calls", "mean", "std"]
    assert out["model_calls"].tolist() == [4, 8]
    assert out["k"].tolist() == [2, 1]

def test_summarise_values():
    out = summarise(make_df(), "sentences", "random")
    assert out["mean"].tolist() == pytest.approx([0.25, 0.02])
    assert out["std"].tolist() == pytest.approx([0.05, 0.01])

def test_summarise_single_seed_std_zero():
    df = make_df()
    out = summarise(df, "sentences", "other")
    assert out["std"].tolist() == [0.0]

def test_summarise_ignores_other_rows():
    out = summarise(make_df(), "sentences", "random")
    assert len(out) == 2
    assert 0.9 not in out["mean"].tolist()

def test_summarise_empty_raises():
    with pytest.raises(ValueError):
        summarise(make_df(), "sentences", "confidence")
    with pytest.raises(ValueError):
        summarise(make_df(), "poker", "random")
