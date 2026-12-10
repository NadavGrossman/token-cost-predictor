# Know the length of the answer before the model writes it

Output tokens are what you pay for, wait on, and reserve memory for. This project predicts that length from the **prompt alone**, for a specific target LLM, before generation starts.

<p align="center">
  <img src="assets/hero.gif" width="720" alt="A prompt is typed, then a ChatGPT length bucket lights up.">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-111827" alt="MIT license"></a>
  <a href="https://www.python.org/downloads/release/python-3110/"><img src="https://img.shields.io/badge/python-3.11-3776AB" alt="Python 3.11"></a>
  <a href="https://huggingface.co/Nadi-Boss"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-6%20checkpoints-FFD21E" alt="Checkpoints on Hugging Face"></a>
</p>

<br>

| | On English WildChat, predicting ChatGPT |
|---|---|
| **58.7%** | right length quartile. Chance is 25%. |
| **91.2%** | within one quartile of the truth. |
| **−40%** | average queue wait when an 8-bucket forecast sets priority, at 90% load. |

The same idea, two heads:

| You ask for | You get |
|---|---|
| A **bucket** | Short, medium, long, or very long. Four quartiles, or eight finer slices. |
| A **number** | A median token count, plus an 80% range and a 95% range. |

Each checkpoint is trained for one target model. `wildchat` predicts ChatGPT on [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M). `llama8b_generated` predicts Llama 3.1 8B.

## Try it

Python 3.11 and [uv](https://docs.astral.sh/uv/). The weights are public. No token, no training set.

```bash
uv sync

uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'Nadi-Boss/token-cost-wildchat-distilbert-regression',
    local_dir='models/wildchat/regression',
)
"

uv run python -m token_cost.predict \
  --dataset wildchat --mode regression \
  --text "Explain quicksort in one paragraph."
```

The printout is three lines: a median token count, an 80% range, and a 95% range.

For a bucket instead of a number, download `Nadi-Boss/token-cost-wildchat-distilbert-4bucket` into `models/wildchat/classification` and run:

```bash
uv run python -m token_cost.predict \
  --dataset wildchat --mode classification \
  --text "Explain quicksort in one paragraph."
```

## Why the length is predictable

ChatGPT answers on WildChat are heavy-tailed. A quartile cut puts a quarter of them under 229 tokens and a quarter past 592. The long tail is where the money and the wait go.

<p align="center">
  <img src="report/fig1_distribution.png" width="720" alt="Histogram of ChatGPT answer lengths, split into four equal buckets.">
</p>

A small encoder reads the prompt and picks the bucket, or predicts the count directly. DistilBERT uses a 256-token window. ModernBERT-large uses 2,048 tokens, which matters once the prompt itself is long.

```mermaid
flowchart LR
  A[Prompt] --> B[Encoder]
  B --> C[Length bucket]
  B --> D[Median and range]
  C --> E[Serve the short answers first]
  D --> E
```

## What the test set says

Held-out WildChat, 45,001 prompts. The blue bar is the encoder. The orange bar is a rule that only looks at how long the prompt is.

<p align="center">
  <img src="report/fig2_accuracy.png" width="720" alt="Four-way DistilBERT reaches 58.7% accuracy against a 33.1% prompt-length rule.">
</p>

<p align="center">
  <img src="report/fig5_accuracy_8way.png" width="720" alt="Eight-way ModernBERT-large reaches 43.4% accuracy. Chance is 12.5%.">
</p>

Mistakes stay next door. On the four-way model, 71% of truly short answers are called short, and a wrong call usually lands in the neighboring bucket.

<p align="center">
  <img src="report/fig3_confusion.png" width="640" alt="Confusion matrix. Errors concentrate on the neighboring length bucket.">
</p>

## What that does to a queue

Treat the bucket as a priority: predicted-short answers go first. In a simulated single-server queue at 90% load, arrival order waits 66.8 seconds on average. DistilBERT's four buckets bring that to 44.6 seconds (−33%). ModernBERT's eight buckets bring it to 40.0 seconds (−40%). An oracle that knows the true length gets to 29.7 seconds.

<p align="center">
  <img src="report/fig4_queue_results.png" width="720" alt="Average wait falls from 66.8 seconds in arrival order to 40.0 seconds with the eight-bucket forecast.">
</p>

## Checkpoints

All six are public under [Nadi-Boss](https://huggingface.co/Nadi-Boss).

| Checkpoint | Predicts | Head |
|---|---|---|
| [wildchat DistilBERT regression](https://huggingface.co/Nadi-Boss/token-cost-wildchat-distilbert-regression) | ChatGPT | Median and range |
| [wildchat DistilBERT, 4 buckets](https://huggingface.co/Nadi-Boss/token-cost-wildchat-distilbert-4bucket) | ChatGPT | Quartiles |
| [wildchat ModernBERT, 4 buckets](https://huggingface.co/Nadi-Boss/token-cost-wildchat-modernbert-4bucket) | ChatGPT | Quartiles, 2,048-token window |
| [wildchat ModernBERT, 8 buckets](https://huggingface.co/Nadi-Boss/token-cost-wildchat-modernbert-8bucket) | ChatGPT | Eight slices, 2,048-token window |
| [Llama 3.1 8B regression](https://huggingface.co/Nadi-Boss/token-cost-llama8b-distilbert-regression) | Llama 3.1 8B | Median and range |
| [Llama 3.1 8B, 4 buckets](https://huggingface.co/Nadi-Boss/token-cost-llama8b-distilbert-4bucket) | Llama 3.1 8B | Quartiles |

<details>
<summary><b>Download every checkpoint</b></summary>

<br>

```bash
uv run python << 'PY'
from huggingface_hub import snapshot_download

CHECKPOINTS = {
    "Nadi-Boss/token-cost-llama8b-distilbert-4bucket": "models/llama8b_generated/classification",
    "Nadi-Boss/token-cost-llama8b-distilbert-regression": "models/llama8b_generated/regression",
    "Nadi-Boss/token-cost-wildchat-distilbert-4bucket": "models/wildchat/classification",
    "Nadi-Boss/token-cost-wildchat-distilbert-regression": "models/wildchat/regression",
    "Nadi-Boss/token-cost-wildchat-modernbert-4bucket": "models/wildchat/classification/ModernBERT-large_seq2048",
    "Nadi-Boss/token-cost-wildchat-modernbert-8bucket": "models/wildchat/classification/ModernBERT-large_seq2048_k8",
}

for repo_id, local_dir in CHECKPOINTS.items():
    snapshot_download(repo_id, local_dir=local_dir)
    print(f"{repo_id} -> {local_dir}")
PY
```

The 8-bucket model is the one that needs the extra flags:

```bash
uv run python -m token_cost.predict \
  --dataset wildchat --mode classification \
  --encoder modernbert --n-buckets 8 \
  --text "Explain quicksort in one paragraph."
```

</details>

<details>
<summary><b>Train and evaluate</b></summary>

<br>

The published numbers above come from labeled splits that are too large to ship in git. WildChat prompts are public ([allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)); the `wildchat` run keeps at most 300,000 rows. Llama prompts come from LMSYS-Chat-1M, which is gated. Once `data/<dataset>/splits/` exists:

```bash
uv run python -m token_cost.experiments --mode regression
uv run python -m token_cost.experiments --mode classification

uv run python -m token_cost.train \
  --dataset wildchat --mode classification --encoder modernbert --n-buckets 8

uv run python -m token_cost.evaluate \
  --dataset wildchat --mode classification --encoder modernbert --n-buckets 8

uv run python -m token_cost.simulate_queue --dataset wildchat
```

Base encoders, used only when training from scratch, are the public Hub models `distilbert-base-uncased` and `answerdotai/ModernBERT-large`.

```bash
uv run python -m unittest discover -s tests
```

</details>

## License

[MIT](LICENSE). Copyright (c) 2026 Gal Mund and Nadav Grossman.
