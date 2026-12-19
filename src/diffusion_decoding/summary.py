import pandas as pd

def summarise(df: pd.DataFrame, task: str, method: str) -> pd.DataFrame:
    chosen = df[(df["task"] == task) & (df["method"] == method)]
    if len(chosen) == 0:
        raise ValueError
    grouped = chosen.groupby("k").agg(
        model_calls=("model_calls", "first"),
        mean=("invalid_rate", "mean"),
        std=("invalid_rate", "std"),
    )
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped.reset_index().sort_values("model_calls").reset_index(drop=True)
