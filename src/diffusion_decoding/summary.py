import pandas as pd

def summarise(df: pd.DataFrame, task: str, method: str) -> pd.DataFrame:
    chosen = df[(df["task"] == task) & (df["method"] == method)]
    if len(chosen) == 0:
        raise ValueError
    columns = {
        "model_calls": ("model_calls", "mean"),
        "mean": ("invalid_rate", "mean"),
        "std": ("invalid_rate", "std"),
    }
    if "passes" in chosen.columns:
        columns["passes"] = ("passes", "mean")
    grouped = chosen.groupby("k").agg(**columns)
    grouped["std"] = grouped["std"].fillna(0.0)
    if "passes" in grouped.columns:
        grouped["passes"] = grouped["passes"].fillna(grouped["model_calls"])
    return grouped.reset_index().sort_values("model_calls").reset_index(drop=True)

def error_reduction(df: pd.DataFrame, task: str, method: str, baseline: str) -> pd.DataFrame:
    a = summarise(df, task, method)[["k", "mean"]].rename(columns={"mean": "method_mean"})
    b = summarise(df, task, baseline)[["k", "mean"]].rename(columns={"mean": "baseline_mean"})
    merged = a.merge(b, on="k")
    merged["reduction"] = 1 - merged["method_mean"] / merged["baseline_mean"]
    return merged
