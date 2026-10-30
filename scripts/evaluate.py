#!/usr/bin/env python3
"""Evaluate an exported model using accuracy, pass@16, or test-time voting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

DATASETS = ("math500", "minervamath", "olympiadbench", "amc23", "aime2024", "aime2025")
PASS_DATASETS = {"amc23", "aime2024", "aime2025"}


def vote_index(predictions, weights, equivalent):
    groups = []
    for index, (answer, weight) in enumerate(zip(predictions, weights)):
        for group in groups:
            if equivalent(answer, group["answer"]):
                group["weight"] += weight
                break
        else:
            groups.append({"answer": answer, "weight": weight, "index": index})
    return max(groups, key=lambda group: group["weight"])["index"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exported Hugging Face model directory")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=7680)
    parser.add_argument("--max-prompt-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--voting", action="store_true", help="Compute majority and quality-weighted voting")
    parser.add_argument("--voting-samples", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or args.voting_samples < 1 or args.max_prompt_tokens < 1:
        parser.error("Batch size, voting samples, and prompt limit must be positive")
    if args.max_prompt_tokens + args.max_new_tokens > args.max_model_len:
        parser.error("Prompt limit plus generation limit exceeds --max-model-len")
    from datasets import Dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from verl.utils.reward_score.math_reward import compute_score, is_equiv

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size,
              trust_remote_code=True, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
              max_num_batched_tokens=args.max_model_len)
    result = {"model": args.model, "seed": args.seed, "datasets": {}}
    for name in args.datasets:
        rows = list(Dataset.from_parquet(str(args.data_dir / name / "test.parquet")))
        eligible = []
        for row in rows:
            ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
            if len(ids) <= args.max_prompt_tokens:
                eligible.append((row, ids))
        if not eligible:
            raise ValueError(f"No questions fit the prompt budget in {name}")
        samples = args.voting_samples if args.voting else (16 if name in PASS_DATASETS else 1)
        params = SamplingParams(n=samples, temperature=args.temperature if samples > 1 else 0,
                                top_p=args.top_p if samples > 1 else 1.0,
                                top_k=-1, max_tokens=args.max_new_tokens)
        totals = defaultdict(float)
        for start in range(0, len(eligible), args.batch_size):
            batch = eligible[start:start + args.batch_size]
            outputs = llm.generate([{"prompt_token_ids": ids} for _, ids in batch], params)
            for (row, _), output in zip(batch, outputs):
                scores = [compute_score(candidate.text, row["reward_model"]["ground_truth"], False)
                          for candidate in output.outputs]
                correct = [float(score["acc"]) for score in scores]
                totals["accuracy"] += sum(correct) / len(correct)
                totals["pass"] += max(correct)
                if args.voting:
                    predictions = [str(score["pred"]) for score in scores]
                    majority = vote_index(predictions, [1.0] * samples, is_equiv)
                    weights = []
                    for candidate in output.outputs:
                        values = candidate.probe_logits
                        if not values:
                            raise RuntimeError("Quality voting requires the ARROL vLLM backend and quality head")
                        weights.append(float(values[-1]))
                    quality = vote_index(predictions, weights, is_equiv)
                    totals["majority"] += correct[majority]
                    totals["quality_vote"] += correct[quality]
        count = len(eligible)
        metrics = {"questions": count, "filtered_questions": len(rows) - count,
                   f"accuracy@{samples}": totals["accuracy"] / count,
                   f"pass@{samples}": totals["pass"] / count}
        if args.voting:
            metrics.update({f"majority@{samples}": totals["majority"] / count,
                            f"quality_vote@{samples}": totals["quality_vote"] / count})
        result["datasets"][name] = metrics
        print(name, json.dumps(metrics))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
