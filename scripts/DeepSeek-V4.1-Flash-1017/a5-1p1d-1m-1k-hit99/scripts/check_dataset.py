"""Check the realized token shape of a generated AISBench GSM8K dataset."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def _summary(lengths):
    return {"min": min(lengths), "max": max(lengths), "count": len(lengths)}


def _shared_tokens(prefix, sequence):
    for index, (left, right) in enumerate(zip(prefix, sequence)):
        if left != right:
            return index
    return min(len(prefix), len(sequence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("prefix", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    with args.prefix.open(encoding="utf-8") as file:
        prefix = tokenizer.encode(json.loads(next(file))["question"], add_special_tokens=False)
    lengths, shared = [], []
    with args.dataset.open(encoding="utf-8") as file:
        for line in file:
            sequence = tokenizer.encode(json.loads(line)["question"], add_special_tokens=False)
            lengths.append(len(sequence))
            shared.append(_shared_tokens(prefix, sequence))
    print(json.dumps({"prefix_tokens": len(prefix), "input_tokens": _summary(lengths),
                      "shared_prefix_tokens": _summary(shared)}, indent=2))


if __name__ == "__main__":
    main()
