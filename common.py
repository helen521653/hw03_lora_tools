"""Общий код для train.py и predict.py: промпт, разбор ответа, загрузка модели."""
import json
import random
import re

MODEL_ID = "Qwen/Qwen3.5-0.8B"

SYSTEM_PROMPT = (
    "You are a function-calling assistant. You are given a user request and a list of "
    "available tools (functions) in JSON.\n"
    "Answer ONLY with a JSON list of calls: "
    '[{"name": "<function name>", "arguments": {<argument name>: <value>}}, ...]\n'
    "Rules:\n"
    "- Use only tools from the list and only their parameter names.\n"
    "- Keep value types as the parameter types say: numbers without quotes, "
    "strings in quotes, true/false for booleans, JSON lists for lists.\n"
    "- If the request needs several calls, put all of them in the list.\n"
    "- If no tool from the list can fulfil the request, answer with an empty list: []\n"
    "- No explanations, no markdown, only the JSON list.\n\n"
    "Available tools:\n{tools}"
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def format_answer(calls):
    """Эталонный ответ модели: компактный JSON-список вызовов."""
    return json.dumps(
        [{"name": c["name"], "arguments": c.get("arguments", {})} for c in calls],
        ensure_ascii=False,
    )


def build_messages(example, shots=()):
    """Сообщения чата. shots — примеры для few-shot, у каждого есть answers."""
    tools_text = ("(given in each user message)" if shots
                  else json.dumps(example["tools"], ensure_ascii=False))
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.replace("{tools}", tools_text)}]
    for s in shots:
        # у примера в промпте свой список инструментов, поэтому он идёт в тексте запроса
        msgs.append({"role": "user", "content":
                     "Available tools:\n" + json.dumps(s["tools"], ensure_ascii=False)
                     + "\n\nRequest: " + s["query"]})
        msgs.append({"role": "assistant", "content": format_answer(s["answers"])})
    if shots:
        msgs.append({"role": "user", "content":
                     "Available tools:\n" + json.dumps(example["tools"], ensure_ascii=False)
                     + "\n\nRequest: " + example["query"]})
    else:
        msgs.append({"role": "user", "content": example["query"]})
    return msgs


def build_prompt(tokenizer, example, shots=()):
    """Текст промпта до ответа ассистента (режим рассуждений выключен)."""
    return tokenizer.apply_chat_template(
        build_messages(example, shots), tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def make_negatives(rows, frac, seed=0):
    """Примеры без подходящего инструмента тем же приёмом, что в dev/test:
    из списка убираем все нужные инструменты. Если список опустел, добавляем
    1–3 посторонних инструмента из других примеров train."""
    rng = random.Random(seed)
    n_neg = int(round(len(rows) * frac / (1 - frac)))  # доля frac в итоговом наборе
    pool = [t for r in rows for t in r["tools"]]
    out = []
    for r in rng.sample(rows, n_neg):
        need = {a["name"] for a in r["answers"]}
        tools = [t for t in r["tools"] if t["name"] not in need]
        if not tools:
            k = rng.choice([1, 1, 2, 2, 3])
            while len(tools) < k:
                t = rng.choice(pool)
                if t["name"] not in need and t["name"] not in {x["name"] for x in tools}:
                    tools.append(t)
        rng.shuffle(tools)
        out.append({"id": r["id"] + "_neg", "query": r["query"], "tools": tools, "answers": []})
    return out


def pick_shots(train_rows, seed=0):
    """Три коротких примера для few-shot: вызов одной функции, два вызова и пример без инструмента."""
    rng = random.Random(seed)
    short = [r for r in train_rows if len(json.dumps(r["tools"])) < 900]
    one = rng.choice([r for r in short if len(r["answers"]) == 1])
    two = rng.choice([r for r in short if len(r["answers"]) == 2 and r["id"] != one["id"]])
    neg_src = rng.choice([r for r in short if r["id"] not in (one["id"], two["id"])
                          and any(t["name"] not in {a["name"] for a in r["answers"]} for t in r["tools"])])
    neg = make_negatives([neg_src], frac=0.5, seed=seed)[0]
    return [one, neg, two]


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def parse_calls(text):
    """Достаёт JSON-список вызовов из ответа модели. None, если не разобралось."""
    text = _THINK_RE.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            obj = [obj]
        if isinstance(obj, list) and all(isinstance(c, dict) for c in obj):
            calls = []
            for c in obj:
                if not isinstance(c.get("name"), str):
                    return None
                args = c.get("arguments", c.get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        return None
                if not isinstance(args, dict):
                    return None
                calls.append({"name": c["name"], "arguments": args})
            return calls
        return None
    return None


# LoRA-модули. Только модули текстовой модели (model.layers.N...), чтобы не задеть визуальную часть.
ATTN_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",          # 6 слоёв обычного внимания
                "in_proj_qkv", "in_proj_z", "out_proj"]          # 18 слоёв Gated DeltaNet
MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]


def target_regex(targets):
    mods = ATTN_MODULES + (MLP_MODULES if targets == "all" else [])
    return r".*layers\.\d+\..*\.(" + "|".join(mods) + r")$"
