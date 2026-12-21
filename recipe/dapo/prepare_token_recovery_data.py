"""Prepare disjoint train and evaluation sets from the single-turn DAPO-Math-17k parquet."""

import argparse
import hashlib
import random
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DAPO_REVISION = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"


def prepare_split(source: Path, destination: Path, holdout_size: int, seed: int, keep_train_rows: bool = False):
    parquet = pq.ParquetFile(source)
    questions = {}
    conflicts = set()
    for batch in parquet.iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            (message,) = row["prompt"]
            if message["role"] != "user":
                raise ValueError("Expected a single user message in each DAPO prompt")
            question = message["content"]
            first = questions.setdefault(question, row)
            if first["reward_model"]["ground_truth"] != row["reward_model"]["ground_truth"]:
                conflicts.add(question)

    ordered = sorted(questions.keys() - conflicts)
    if not 0 < holdout_size < len(ordered):
        raise ValueError(f"holdout-size must be between 1 and {len(ordered) - 1}")
    random.Random(seed).shuffle(ordered)
    holdout = ordered[:holdout_size]
    schema = parquet.schema_arrow
    pq.write_table(
        pa.Table.from_pylist([questions[k] for k in holdout], schema=schema), destination / "holdout.parquet"
    )
    train_path = destination / "train.parquet"
    if keep_train_rows:
        # DAPO samples rows. Route every copy of a held-out question away from training.
        held_out_questions = pa.array(holdout)
        with pq.ParquetWriter(train_path, schema) as writer:
            for batch in parquet.iter_batches(batch_size=32768):
                prompts = pc.list_element(batch.column("prompt"), 0).field("content")
                writer.write_batch(batch.filter(pc.invert(pc.is_in(prompts, value_set=held_out_questions))))
    else:
        train = pa.Table.from_pylist([questions[k] for k in ordered[holdout_size:]], schema=schema)
        pq.write_table(train, train_path)
    print(
        f"DAPO: {pq.read_metadata(train_path).num_rows} training rows, {holdout_size} unique holdout prompts.",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the original DAPO parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-size", type=int, default=512)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--keep-train-rows", action="store_true", help="Keep original DAPO row frequencies in training")
    args = parser.parse_args()
    if args.source is None:
        from huggingface_hub import hf_hub_download

        source = Path(
            hf_hub_download(
                "BytedTsinghua-SIA/DAPO-Math-17k",
                "data/dapo-math-17k.parquet",
                repo_type="dataset",
                revision=DAPO_REVISION,
            )
        )
        source_key = DAPO_REVISION
    else:
        source = args.source
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        source_key = digest.hexdigest()

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{source_key}-seed{args.split_seed}-holdout{args.holdout_size}"
    if args.keep_train_rows:
        dest = dest.with_name(dest.name + "-original-rows")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "split"
            staged.mkdir()
            prepare_split(source, staged, args.holdout_size, args.split_seed, args.keep_train_rows)
            try:
                staged.rename(dest)
            except OSError:
                if not dest.is_dir():  # Another run may have published the same split.
                    raise
    for name in ("train", "holdout"):
        if not (dest / f"{name}.parquet").is_file():
            raise FileNotFoundError(f"Incomplete DAPO split at {dest}")
    print(dest)


if __name__ == "__main__":
    main()
