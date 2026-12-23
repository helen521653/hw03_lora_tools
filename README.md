# ДЗ 3. LoRA: Qwen3.5-0.8B учится вызывать инструменты

**ФИО:** Лыкова Елена · **Группа:** М05-512д

Адаптер: [helen120/qwen3.5-0.8b-lora-tools](https://huggingface.co/helen120/qwen3.5-0.8b-lora-tools)

## Файлы

| Файл | Что это |
| --- | --- |
| `common.py` | промпт, разбор ответа модели, сборка примеров без инструмента |
| `train.py` | обучение адаптера (LoRA / QLoRA / DoRA) |
| `predict.py` | ответы модели на JSONL с запросами |
| `collect.py` | добавляет строку в `experiments.csv` (метрика на dev + время и память из `run_info.json`) |
| `score.py` | метрика из материалов задания |
| `train.ipynb` | весь прогон в Colab: базовые замеры, варианты, итоговый адаптер, test |
| `experiments.csv` | результаты вариантов |
| `test_answers_base.jsonl`, `test_answers.jsonl` | ответы базовой модели (zero-shot) и итогового адаптера на test |
| `report.md` | отчёт |

## Установка

Colab с T4 или своя GPU, Python 3.10+.

```bash
pip install -r requirements.txt
# данные из материалов задания положить в data/: train.jsonl, dev.jsonl, test_inputs.jsonl
```

## Обучение итогового адаптера

```bash
python train.py --output adapters/final --rank 16 --alpha 32 --targets all --neg_frac 0.2 --epochs 1
```

Варианты для сравнения (первые 2000 примеров train):

```bash
python train.py --output adapters/lora_r8_all  --train_limit 2000 --rank 8  --alpha 16 --targets all
python train.py --output adapters/lora_r8_attn --train_limit 2000 --rank 8  --alpha 16 --targets attn
python train.py --output adapters/lora_r32_all --train_limit 2000 --rank 32 --alpha 64 --targets all
python train.py --output adapters/qlora_r8_all --train_limit 2000 --rank 8  --alpha 16 --targets all --quant 4bit
python train.py --output adapters/dora_r8_all  --train_limit 2000 --rank 8  --alpha 16 --targets all --dora
```

## Ответы модели

```bash
# итоговый адаптер
python predict.py --adapter helen120/qwen3.5-0.8b-lora-tools --input data/test_inputs.jsonl --output test_answers.jsonl
# базовая модель, zero-shot
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
# базовая модель, 3 примера в промпте (примеры берутся из data/train.jsonl)
python predict.py --adapter none --shots 3 --input data/dev.jsonl --output dev_base_3shot.jsonl
# метрика на dev
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

Генерация жадная, батч 16, веса в float32, вычисления в fp16 (как при обучении). Для QLoRA-адаптера `predict.py` сам загружает базовую модель в 4 битах (по `run_info.json` адаптера).
