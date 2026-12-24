#!/usr/bin/env python3
"""Ответы модели на файл с запросами и инструментами.

    python predict.py --adapter <путь или id адаптера> --input data/test_inputs.jsonl --output test_answers.jsonl
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
    python predict.py --adapter none --shots 3 --input data/dev.jsonl --output dev_answers_3shot.jsonl

Генерация жадная. Строка ответа: {"id": ..., "calls": [...]}; если ответ не разобрался, calls = null.
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEVICE_MAP = {"": 0} if torch.cuda.is_available() else "cpu"  # CPU только для проверки кода

from common import MODEL_ID, build_prompt, parse_calls, pick_shots, read_jsonl, write_jsonl


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="путь, id на HF Hub или none")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--allow_cpu", action="store_true", help="разрешить запуск без GPU (только для проверки кода)")
    ap.add_argument("--shots", type=int, choices=[0, 3], default=0, help="примеры в промпте (для базовой модели)")
    ap.add_argument("--train", default="data/train.jsonl", help="откуда брать примеры для --shots 3")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--raw", help="куда сохранить сырые ответы модели (для разбора ошибок)")
    return ap.parse_args()


def adapter_info(adapter):
    """run_info.json рядом с адаптером: нужен, чтобы QLoRA-адаптер грузить на 4-битную модель."""
    if os.path.isdir(adapter):
        path = os.path.join(adapter, "run_info.json")
    else:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(adapter, "run_info.json")
        except Exception:
            return {}
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_model(model_id, adapter):
    use_adapter = adapter.lower() != "none"
    info = adapter_info(adapter) if use_adapter else {}
    quant_cfg = None
    if info.get("quant") == "4bit":
        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16,
                                       bnb_4bit_use_double_quant=True)
    # тот же класс и та же точность весов, что при обучении
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32,
                                                 quantization_config=quant_cfg, device_map=DEVICE_MAP)
    if use_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size, max_new_tokens):
    outs = [None] * len(prompts)
    # сортируем по длине, чтобы в батче было меньше паддинга; порядок фиксирован
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                               tokenizer.eos_token_id])
        for j, i in enumerate(idx):
            outs[i] = tokenizer.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{min(s + batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def main():
    args = parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("GPU не найден. В Colab: Среда выполнения -> Сменить среду выполнения -> T4 GPU. "
                         "Для проверки кода на CPU добавьте --allow_cpu.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_jsonl(args.input)
    shots = pick_shots(read_jsonl(args.train)) if args.shots else ()
    prompts = [build_prompt(tokenizer, r, shots) for r in rows]

    model = load_model(args.model, args.adapter)
    texts = generate(model, tokenizer, prompts, args.batch_size, args.max_new_tokens)

    answers = [{"id": r["id"], "calls": parse_calls(t)} for r, t in zip(rows, texts)]
    write_jsonl(args.output, answers)
    if args.raw:
        write_jsonl(args.raw, [{"id": r["id"], "raw": t} for r, t in zip(rows, texts)])
    bad = sum(a["calls"] is None for a in answers)
    print(f"готово: {len(answers)} ответов, не разобралось: {bad}")


if __name__ == "__main__":
    main()
