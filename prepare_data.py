"""Prepare intent-routing splits from a user-supplied labeled JSONL file.

Each input line: {"query": "...", "intent": "appointment", "group_id": "..."}
No example questions or datasets are bundled with this public code.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from config import INTENT_TO_CODE, SYSTEM_PROMPT


def load_samples(path):
    samples = []
    seen = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        query = sample["query"].strip()
        intent = sample["intent"]
        if not query or intent not in INTENT_TO_CODE:
            raise ValueError("Each sample needs a nonempty query and valid intent")
        if query in seen:
            if seen[query] != intent:
                raise ValueError(f"Conflicting labels for query: {query!r}")
            continue
        seen[query] = intent
        samples.append({"query": query, "intent": intent,
                        "group_id": str(sample.get("group_id", query))})
    return samples


def split_by_group(samples, seed=42, val_ratio=0.2, test_ratio=0.2):
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample["intent"], {}).setdefault(sample["group_id"], []).append(sample)
    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for intent, groups in grouped.items():
        keys = list(groups)
        if len(keys) < 3:
            raise ValueError(f"{intent} needs at least three independent groups")
        rng.shuffle(keys)
        n_test = max(1, int(len(keys) * test_ratio))
        n_val = max(1, int(len(keys) * val_ratio))
        if n_test + n_val >= len(keys):
            n_val = len(keys) - n_test - 1
        for i, key in enumerate(keys):
            target = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            splits[target].extend(groups[key])
    return splits


def as_messages(sample):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample["query"]},
        {"role": "assistant", "content": json.dumps(
            {"intent": INTENT_TO_CODE[sample["intent"]]}, ensure_ascii=False)},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Private labeled source JSONL")
    parser.add_argument("--output", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    splits = split_by_group(load_samples(args.input), seed=args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, samples in splits.items():
        path = output / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(as_messages(s), ensure_ascii=False)
                                  for s in samples) + "\n", encoding="utf-8")
        print(name, len(samples), dict(Counter(s["intent"] for s in samples)))


if __name__ == "__main__":
    main()

