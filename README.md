# diffusion-decoding

How often does parallel decoding in a masked diffusion language model produce invalid output, can that rate be predicted exactly, and what does it cost to reduce it?

A diffusion language model starts from a sequence of `[MASK]` tokens and can fill several positions per model run. Positions filled in the same run are drawn independently, so combinations that never occur in the language can appear. This repository measures that effect on toy languages where validity can be checked exactly, and compares ways of reducing it. On two toy languages, the invalid rate of parallel decoding matches the product of per-position marginals (76.0% for hands, 97.5% for sentences), and speculative decoding recovers the sequential invalid rate with about 40% fewer waiting steps at k = 4.

## Results

Sentences (8 tokens), 10,000 samples per setting, mean over decoding seeds 0, 1, 2. "Waiting steps" counts model runs that must happen one after another; "total runs" counts all model runs.

| Decoder | Invalid | Waiting steps | Total runs |
|---|---|---|---|
| parallel (all 8 positions in one run) | 97.4% | 1 | 1 |
| random, 4 positions per run | 62.3% | 2 | 2 |
| random, 2 positions per run | 25.0% | 4 | 4 |
| confidence decoding, 2 per run | 11.3% | 4 | 4 |
| confidence threshold 0.3 | 9.1% | 4.0 | 4.0 |
| speculative (draft 4, verify), 4 per round | 1.3% | 4.6 | 8.7 |
| sequential (1 position per run) | 1.3% | 8 | 8 |

A speculative round is one draft run followed by one batch of verification runs; waiting steps count the draft run plus one wait for the batch.

The plot below shows the invalid rate (log scale) against waiting steps in the left panel and against total model runs in the right panel, with one colour and marker per method and a dashed line at the 97.5% independence prediction. At 4 waiting steps, random decoding gives 25.0% invalid and confidence decoding 11.3%, while speculative decoding at k = 4 gives 1.3% at 4.6 waiting steps; in the right panel speculative decoding needs more total runs (8.7) than the others.

![Invalid rate against waiting steps (left) and total model runs (right) for random, confidence, threshold and speculative decoding. Speculative decoding stays near the sequential rate while the other methods rise as steps fall.](results/sweep.png)

- **Parallel decoding fails as independence predicts.** The probability that independently drawn positions form a valid sequence is the sum, over valid sequences, of the product of per-position marginals. This gives 76.0% invalid for two-token hands and 97.5% for sentences. Measured: 76.2% and 97.4%, with the theory inside the 95% Wilson interval for every seed. Sequential decoding gives 0.28% (hands) and 1.3% (sentences).
- **Invalid rate rises steeply with positions per run:** 1.3%, 25.0%, 62.3%, 97.3% for k = 1, 2, 4, 8 random positions per run.
- **Confidence decoding** (fill the k most confident masked positions per run) removes about 55% of the errors at k = 2 (25.0% to 11.3%) and does not help at k = 4 (62.3% against 64.7%). A confidence threshold at the same number of runs does slightly better (9.1% at 4.0 runs).
- **Speculative decoding** (draft k positions in parallel, verify them against the sequential distribution with an accept/reject rule) keeps the sequential invalid rate (1.3%) with about 40% fewer waiting steps at k = 4 (4.6 against 8), at about 8% more total runs (8.7 against 8). At k = 2 it saves nothing.

## Method

- **Languages** (`data.py`): 10 two-word poker hands, and 8-token sentences `NAME has HAND1 VERB HAND2 .` with two different hands and a verb (`beats` or `loses`) that matches their order. A checker decides validity exactly. Vocabulary: 23 tokens.
- **Model** (`model.py`): a bidirectional transformer encoder (2 layers, width 64, 4 heads, about 103,000 parameters, no causal mask). Trained with masked diffusion: each sequence gets a noise level t drawn uniformly from 0 to 1, each token is hidden with probability t, and cross-entropy is taken on hidden positions only. AdamW, cosine learning-rate decay, fresh samples every step.
- **Decoding** (`decode.py`): start fully masked, sample (temperature 1) the chosen positions from the model's probabilities, write them in, repeat. Compared: parallel, sequential, k random positions per run, confidence decoding, confidence threshold, and speculative draft-and-verify.
- **Theory** (`theory.py`): the product-of-marginals invalid rate, from the data and from the trained model's fully masked output (76.00% / 76.01% for hands, 97.50% / 97.53% for sentences).

## Reproduce

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from the repository root.

```
uv sync
uv run python scripts/make_data.py
uv run python scripts/train.py --task hands
uv run python scripts/train.py --task sentences
uv run python scripts/check_models.py
uv run python scripts/compare_decoding.py
uv run python scripts/sweep.py
uv run python scripts/sweep.py --strategy confidence
uv run python scripts/sweep_threshold.py
uv run python scripts/sweep_speculative.py
uv run python scripts/plot_sweep.py --methods random confidence threshold speculative
uv run pytest
```

All measurements are appended to `results/results.csv`. Training takes under a minute per model on a laptop CPU.

## Layout

```
src/diffusion_decoding/   data, model, decoders, theory, summary helpers
scripts/                  training, checks, sweeps, plotting
tests/                    unit tests (fake models test decoding logic)
results/                  results.csv, loss curves, sweep.png / sweep.pdf
```

## Limitations

- Toy languages. The mechanism (independent filling gives the product of marginals) is general; the numbers are specific to these languages and this model.
- One trained model per language, trained once with seed 0. The seeds 0, 1, 2 vary decoding only, so the error bars do not include training variance. The sequential rates are the trained model's own error floor and depend on that run.
- Costs are counts of model runs, not wall-clock time. The waiting-step cost of speculative decoding assumes the batch of verification runs takes about as long as one run; its total runs are higher than sequential's.
- Confidence decoding and threshold decoding are heuristics with no guarantee; confidence did not help at k = 4. The speculative rule matches the distribution of sequential decoding that fills positions in the same random order. It omits the extra 'bonus' token that the original method samples when every draft is accepted.
- The methods are not new: this is a controlled measurement of known techniques.

## References

- Nie et al., [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), 2025
- Lou, Meng and Ermon, [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834) (SEDD), ICML 2024
- Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), ICML 2023
- Wu et al., [Fast-dLLM](https://arxiv.org/abs/2505.22618), 2025

## License

MIT
