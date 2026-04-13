"""Prepare multi-source QA data for orchestrator–subagent training/evaluation.

Data sources available in the dataset:

  Train (2 sources):
    hotpotqa         90,447
    nq               79,168

  Test (7 sources):
    2wikimultihopqa  12,576
    triviaqa         11,313
    popqa            14,267
    hotpotqa          7,405
    nq                3,610
    musique           2,417
    bamboogle           125

Usage:
    # Register all sources together
    python prepare_data.py

    # Register a specific source only
    python prepare_data.py --source hotpotqa

    # Limit split sizes
    python prepare_data.py --source hotpotqa --train-size 5000 --test-size 500
"""

from __future__ import annotations

import argparse

import pandas as pd

from rllm.data.dataset import DatasetRegistry

TRAIN_PATH = "/local1/data/Search-R1/data/nq_hotpotqa_train/train.parquet"
TEST_PATH = "/local1/data/Search-R1/data/nq_hotpotqa_train/test.parquet"


def process_split(df: pd.DataFrame, source: str | None, max_size: int | None) -> list[dict]:
    if source is not None:
        df = df[df["data_source"] == source]
    if max_size is not None:
        df = df.iloc[:max_size]
    processed = []
    for _, row in df.iterrows():
        answers = row["golden_answers"]
        answer = answers[0] if isinstance(answers, list) and answers else str(answers)
        processed.append({
            "question": row["question"],
            "answer": answer,
            "data_source": row["data_source"],
        })
    print(f"  Processed {len(processed)} examples" + (f" (source={source})" if source else ""))
    return processed


def prepare(source: str | None = None, train_size: int | None = None, test_size: int | None = None):
    print("Loading parquet files...")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    dataset_name = f"qa_{source}" if source else "qa_all"

    print(f"Preparing train split...")
    train_data = process_split(train_df, source, train_size)
    train_dataset = DatasetRegistry.register_dataset(dataset_name, train_data, "train")

    print(f"Preparing test split...")
    test_data = process_split(test_df, source, test_size)
    test_dataset = DatasetRegistry.register_dataset(dataset_name, test_data, "test")

    print(f"Registered '{dataset_name}': {len(train_data)} train, {len(test_data)} test")
    if train_data:
        print(f"Train example: {train_data[0]}")
    if test_data:
        print(f"Test  example: {test_data[0]}")
    return train_dataset, test_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default=None,
                        help="Filter by data_source (nq, triviaqa, popqa, hotpotqa, 2wikimultihopqa, musique, bamboogle). "
                             "Omit to include all sources.")
    parser.add_argument("--train-size", type=int, default=None, help="Max training examples")
    parser.add_argument("--test-size", type=int, default=None, help="Max test examples")
    args = parser.parse_args()

    prepare(source=args.source, train_size=args.train_size, test_size=args.test_size)
