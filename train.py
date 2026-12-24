#!/usr/bin/env python3
"""Обучение адаптера LoRA / QLoRA / DoRA для Qwen3.5-0.8B на вызовы инструментов.

Примеры:
    # итоговый адаптер
    python train.py --output adapters/final --rank 16 --alpha 32 --targets all --neg_frac 0.2
    # вариант для сравнения на части train
    python train.py --output adapters/qlora_r8_all --rank 8 --alpha 16 --targets all --quant 4bit --train_limit 2000

Лосс считается только по ответу ассистента. После обучения в папке адаптера
лежит run_info.json: число обучаемых параметров, время обучения и пиковая память.
"""
import argparse
import json
import os
import random

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)

DEVICE_MAP = {"": 0} if torch.cuda.is_available() else "cpu"  # CPU только для проверки кода

from common import (MODEL_ID, build_prompt, format_answer, make_negatives, read_jsonl,
                    target_regex)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--allow_cpu", action="store_true", help="разрешить запуск без GPU (только для проверки кода)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", choices=["attn", "all"], default="all")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none", help="4bit = QLoRA")
    ap.add_argument("--dora", action="store_true")
    ap.add_argument("--train_limit", type=int, default=0, help="взять первые N примеров train (0 = все)")
    ap.add_argument("--neg_frac", type=float, default=0.2, help="доля примеров без инструмента")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--no_grad_ckpt", action="store_true", help="выключить gradient checkpointing")
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(tokenizer, ex, max_len):
    prompt = build_prompt(tokenizer, ex)
    answer = format_answer(ex["answers"]) + "<|im_end|>\n"
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len:
        return None
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class AnswerOnlyTrainer(Trainer):
    """Лосс по токенам ответа без логитов на всём промпте.

    Стандартный forward считает логиты по словарю (248k) для каждой позиции,
    в float32 это несколько ГБ на батч и OOM на T4. Здесь lm_head применяется
    только к позициям, где есть метка, а результат тот же: кросс-энтропия по ответу.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        base = model.get_base_model()                 # Qwen3_5ForCausalLM с LoRA внутри
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            hidden = base.model(input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"]).last_hidden_state
            shift_labels = labels[:, 1:]
            mask = shift_labels != -100
            logits = base.lm_head(hidden[:, :-1][mask])
        loss = F.cross_entropy(logits.float(), shift_labels[mask], reduction="sum")
        # если Trainer передал число токенов во всём накопленном батче, нормируем на него,
        # иначе возвращаем среднее, и Trainer сам поделит на число шагов накопления
        if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        else:
            loss = loss / mask.sum().clamp(min=1)
        return (loss, None) if return_outputs else loss


def main():
    args = parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("GPU не найден. В Colab: Среда выполнения -> Сменить среду выполнения -> T4 GPU. "
                         "Для проверки кода на CPU добавьте --allow_cpu.")
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = read_jsonl(args.train)
    if args.train_limit:
        rows = rows[:args.train_limit]
    if args.neg_frac > 0:
        rows = rows + make_negatives(rows, args.neg_frac, seed=args.seed)
    random.Random(args.seed).shuffle(rows)
    data = [t for t in (tokenize(tokenizer, r, args.max_len) for r in rows) if t]
    print(f"примеров: {len(data)} (отброшено по длине: {len(rows) - len(data)}), "
          f"без инструмента: {sum(not r['answers'] for r in rows)}")

    quant_cfg = None
    if args.quant == "4bit":
        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16,
                                       bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, quantization_config=quant_cfg, device_map=DEVICE_MAP)
    if quant_cfg is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)

    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                          target_modules=target_regex(args.targets), use_dora=args.dora,
                          bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=os.path.join(args.output, "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        weight_decay=0.0, max_grad_norm=1.0,
        fp16=torch.cuda.is_available(), bf16=False,
        # активации не храним, а пересчитываем на обратном проходе: иначе OOM на длинных батчах
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20, save_strategy="no", report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2, seed=args.seed,
    )
    trainer = AnswerOnlyTrainer(model=model, args=targs, train_dataset=data,
                      data_collator=Collator(tokenizer.pad_token_id))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    info = {"trainable_params": trainable, "train_minutes": round(minutes, 1),
            "peak_memory_gb": round(peak_gb, 2), "train_examples": len(data),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", **vars(args)}
    with open(os.path.join(args.output, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
