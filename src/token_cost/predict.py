"""
Predict output length for one prompt, or cache test-set predictions.

``--text`` scores a single prompt from a checkpoint downloaded into ``models/``.
Without it, this runs the fine-tuned model over the test split and saves one
row per prompt (classification: ``pred_bucket``; regression: ``pred_median``).

Usage:
    uv run python -m token_cost.predict --dataset wildchat --mode regression --text "..."
    uv run python -m token_cost.predict --dataset wildchat --mode classification
"""
import argparse
from pathlib import Path

import pandas as pd

from token_cost import config
from token_cost import targets, tasks
from token_cost.evaluate import model_logits
from token_cost.targets import build_bucket_criteria

def _model_artifact(model_dir: Path, task: tasks.Task) -> dict:
    """Hub checkpoints ship ``bucket_edges.json`` even for the 8-bucket model."""
    names = [task.artifact_filename]
    if task.name == "classification":
        names.append("bucket_edges.json")
    for name in dict.fromkeys(names):
        path = model_dir / name
        if path.exists():
            return tasks.load_artifact(path)
    raise SystemExit(
        f"No {task.artifact_filename} in {model_dir}. "
        "Download the checkpoint first; the Hub repo includes this file."
    )


def score_text(text: str, dataset: str, mode: str = config.DEFAULT_MODE,
               encoder: str | None = None, max_seq_len: int | None = None,
               n_buckets: int | None = None) -> None:
    """Print a length forecast for one prompt. Needs weights, not the test split."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from token_cost.train import get_device

    spec = config.encoder_spec(encoder)
    max_seq_len = spec["max_seq_len"] if max_seq_len is None else max_seq_len
    model_dir = config.model_dir(dataset, mode, encoder, max_seq_len, n_buckets)
    weights = model_dir / "model.safetensors"
    if not weights.exists():
        raise SystemExit(
            f"No weights at {weights}.\n"
            "Download a checkpoint into that folder (see the README)."
        )
    task = tasks.get_task(mode, n_buckets=n_buckets)
    artifact = _model_artifact(model_dir, task)

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    encoded = tokenizer(text, max_length=max_seq_len, truncation=True, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        logits = model(**encoded).logits[0].float().cpu().numpy()

    if mode == "classification":
        bucket = int(logits.argmax())
        print(build_bucket_criteria([int(e) for e in artifact["edges"]])[str(bucket)])
        print(f"bucket {bucket} of {int(artifact.get('n_buckets', len(artifact['edges']) + 1))}")
        return

    mu_log, sigma_log = targets.model_to_log_params(logits[0], logits[1], artifact)
    summary = targets.predict_summary(float(mu_log), float(sigma_log), config.COVERAGE_LEVELS)
    print(f"median {summary['median_tokens']:.0f} output tokens")
    for level, bounds in summary["intervals"].items():
        pct = int(float(level) * 100)
        print(f"{pct}% interval {bounds['low']:.0f}–{bounds['high']:.0f} output tokens")


def main(dataset: str, mode: str = config.DEFAULT_MODE, encoder: str | None = None,
         force: bool = False, max_seq_len: int | None = None,
         n_buckets: int | None = None, batch_size: int | None = None,
         text: str | None = None) -> Path | None:
    if text is not None:
        score_text(text, dataset, mode, encoder, max_seq_len, n_buckets)
        return None

    spec       = config.encoder_spec(encoder)
    max_seq_len = spec["max_seq_len"] if max_seq_len is None else max_seq_len
    paths      = config.dataset_paths(dataset)
    splits_dir = paths["splits_dir"]
    out_path   = config.predictions_file(dataset, mode, encoder, max_seq_len, n_buckets)
    if out_path.exists() and not force:
        raise SystemExit(
            f"[{dataset}] Refusing to overwrite existing predictions at {out_path}. "
            "Pass --force to replace them."
        )

    task     = tasks.get_task(mode, n_buckets=n_buckets)
    config.require(splits_dir / task.artifact_filename, "split artifact")
    config.require(splits_dir / "test.parquet", "test split")
    artifact = tasks.load_artifact(splits_dir / task.artifact_filename)
    test_df  = pd.read_parquet(splits_dir / "test.parquet")

    print(f"[{dataset}] ({mode}) encoder={encoder or config.DEFAULT_ENCODER} "
          f"running model inference over {len(test_df)} test prompts …")
    logits = model_logits(
        test_df, config.model_dir(dataset, mode, encoder, max_seq_len, n_buckets), task, artifact,
        max_seq_len=max_seq_len, batch_size=batch_size,
    )

    out = pd.DataFrame({"id": test_df["id"].to_numpy()})
    if mode == "classification":
        out["pred_bucket"] = logits.argmax(axis=1)
    else:
        mu_log, _ = targets.model_to_log_params(logits[:, 0], logits[:, 1], artifact)
        out["pred_median"] = targets.to_counts(mu_log)

    out.to_parquet(out_path, index=False)
    print(f"Saved -> {out_path}")
    return out_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    parser.add_argument("--mode", default=config.DEFAULT_MODE, choices=list(tasks.MODES))
    parser.add_argument("--encoder", default=config.DEFAULT_ENCODER, choices=list(config.ENCODERS))
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--n-buckets", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--text", default=None,
                        help="Score this one prompt from a downloaded checkpoint.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing predictions parquet.")
    args = parser.parse_args()
    main(dataset=args.dataset, mode=args.mode, encoder=args.encoder,
         force=args.force, max_seq_len=args.max_seq_len, n_buckets=args.n_buckets,
         batch_size=args.batch_size, text=args.text)
