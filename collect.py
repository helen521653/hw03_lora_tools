#!/usr/bin/env python3
"""Добавляет строку в experiments.csv: метрика на dev + run_info.json адаптера.

    python collect.py --name lora_r8_all --pred dev/lora_r8_all.jsonl --adapter adapters/lora_r8_all
    python collect.py --name base_zero_shot --pred dev/base_0shot.jsonl --adapter none
"""
import argparse
import csv
import json
import os

from score import read_jsonl, score

FIELDS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy",
          "dev_name_accuracy", "dev_acc_with_tool", "dev_acc_no_tool", "train_examples",
          "rank", "alpha", "targets", "quant", "dora"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", default="data/dev.jsonl")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--csv", default="experiments.csv")
    args = ap.parse_args()

    res = score(read_jsonl(args.pred)[0], read_jsonl(args.ref)[0])
    info = {}
    if args.adapter != "none":
        with open(os.path.join(args.adapter, "run_info.json")) as f:
            info = json.load(f)
    row = {
        "name": args.name,
        "trainable_params": info.get("trainable_params", 0),
        "train_minutes": info.get("train_minutes", 0),
        "peak_memory_gb": info.get("peak_memory_gb", 0),
        "dev_accuracy": round(res["accuracy"], 4),
        "dev_name_accuracy": round(res["name_accuracy"], 4),
        "dev_acc_with_tool": round(res["by_group"]["с инструментом"][0], 4),
        "dev_acc_no_tool": round(res["by_group"]["без инструмента"][0], 4),
        "train_examples": info.get("train_examples", 0),
        "rank": info.get("rank", ""), "alpha": info.get("alpha", ""),
        "targets": info.get("targets", ""), "quant": info.get("quant", ""),
        "dora": info.get("dora", ""),
    }
    rows = []
    if os.path.exists(args.csv):
        with open(args.csv, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != args.name]
    rows.append(row)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(row)


if __name__ == "__main__":
    main()
