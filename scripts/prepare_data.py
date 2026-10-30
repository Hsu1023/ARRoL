#!/usr/bin/env python3
"""Prepare DAPO-Math-17k and the six mathematical reasoning benchmarks."""

import argparse
import re
from pathlib import Path

INSTRUCTION = (
    "You should first think about the reasoning process in the mind and then provide me with the answer. "
    "And the answer should be of the following format: 'Therefore, the final answer is: $\\boxed{ANSWER}$.' "
    "(without quotes) where ANSWER is just the final number or expression that solves the problem."
)
SOURCES = {
    "dapo17k": ("open-r1/DAPO-Math-17k-Processed", "en", "train", "prompt", "solution"),
    "aime2024": ("math-ai/aime24", "default", "test", "problem", "solution"),
    "aime2025": ("opencompass/AIME2025", None, "test", "question", "answer"),
    "amc23": ("math-ai/amc23", "default", "test", "question", "answer"),
    "olympiadbench": ("math-ai/olympiadbench", "default", "test", "question", "final_answer"),
    "math500": ("HuggingFaceH4/MATH-500", "default", "test", "problem", "answer"),
    "minervamath": ("math-ai/minervamath", "default", "test", "question", "answer"),
}


def convert(example, name):
    _, _, _, question_key, answer_key = SOURCES[name]
    answer = example[answer_key]
    if name == "olympiadbench":
        answer = answer[0]
    answer = str(answer)
    if name in {"aime2024", "olympiadbench"}:
        matches = re.findall(r"\\boxed\{([^}]*)\}", answer)
        if matches:
            answer = matches[-1]
    return {
        "data_source": f"grpo_{name}",
        "prompt": [{"role": "user", "content": str(example[question_key]) + " " + INSTRUCTION}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    from datasets import concatenate_datasets, load_dataset
    for name in args.datasets:
        repo, config, split, _, _ = SOURCES[name]
        if name == "aime2025":
            dataset = concatenate_datasets([
                load_dataset(repo, "AIME2025-I", split=split),
                load_dataset(repo, "AIME2025-II", split=split),
            ])
        else:
            dataset = load_dataset(repo, config, split=split)
        dataset = dataset.map(lambda row: convert(row, name), remove_columns=dataset.column_names)
        destination = args.output / name / f"{split}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(str(destination))
        print(f"{name}: {len(dataset)} questions -> {destination}")


if __name__ == "__main__":
    main()
