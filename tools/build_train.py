import json
from openpyxl import load_workbook

DATA = "../data/"
system = open(DATA + "system_prompt.txt", encoding="utf-8").read().strip()

# 1. rows from train_raw.jsonl
rows = [json.loads(l) for l in open(DATA + "train_raw.jsonl", encoding="utf-8") if l.strip()]

# 2. rows from the Excel sheet
ws = load_workbook(DATA + "data_starter.xlsx", data_only=True).worksheets[0]
it = ws.iter_rows(values_only=True)
header = [str(h).strip().lower() for h in next(it)]
for r in it:
    d = dict(zip(header, r))
    if not d.get("message"):
        continue
    nh = d["needs_human"]
    nh = nh if isinstance(nh, bool) else str(nh).strip().lower() in ("true", "1", "yes")
    rows.append({"id": str(d["id"]), "message": str(d["message"]).strip(),
                 "category": d["category"], "urgency": d["urgency"], "needs_human": nh})

# 3. merged file (for checking)
with open(DATA + "train_all.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 4. chat-format file (for Unsloth)
with open(DATA + "train_chat.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        answer = json.dumps({"category": r["category"], "urgency": r["urgency"],
                             "needs_human": r["needs_human"]})
        f.write(json.dumps({"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": r["message"]},
            {"role": "assistant", "content": answer}]}, ensure_ascii=False) + "\n")

print(f"Done: {len(rows)} rows")