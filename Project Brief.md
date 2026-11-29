# Fine-tuning project: customer-message triage

## The task
A fictional online shop in Malaysia receives customer messages. The model reads one message and answers with only this JSON:

```json
{"category": "delivery", "urgency": "medium", "needs_human": false}
```

`category` is one of six values, `urgency` is low, medium or high, and `needs_human` is true or false. The rules for each label are in `LABELING_GUIDE.md`. The prompt that goes with every message is in `data/system_prompt.txt`.

## What is here
| Path | What it is |
|---|---|
| `LABELING_GUIDE.md` | The rules the labels follow |
| `data/train_raw.jsonl` | 157 labelled messages to train on, one per line: `id`, `message`, `category`, `urgency`, `needs_human` |
| `data/test_raw.jsonl` | 50 labelled messages held out for scoring (30 standard, 20 hard). **Never train on these** |
| `data/data_starter.xlsx` | 50 more labelled messages in an Excel sheet, same columns as `train_raw.jsonl` (ids S001 to S050), with dropdowns on the label columns and a `labels` sheet with the rules. Extra training data, or a template for your own rows |
| `data/system_prompt.txt` | The instruction used for every message, for the base and the tuned model alike |
| `tools/check_dataset.py` | Checks labels, duplicates, and train/test overlap before you train |



Python 3 is enough for the command-line tools.

