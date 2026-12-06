"""build_requests.py -- head-to-head quality requests (2026-12-06), Qwen4 abl-w5gptq vs 3.8 FN r0i6g, both served by
their production launcher profiles. Writes h2h/requests/{aime,mmlu,writing}.jsonl in gen_drive.py's format
({"id", "request"}). Identical requests go to both models.
  aime:    AIME 2025 I+II (30, $ML_EVAL/data/aime2025), greedy, reasoning_effort xhigh (both templates take it),
           max_tokens 40000 (the servers' thinking budget closes reasoning at 32768).
  mmlu:    MMLU-Pro test, the first 20 rows of each of the 14 categories (280; h2h/data-mmlupro, fetched from the HF
           datasets-server), 10 options A-J, greedy, reasoning_effort low, max_tokens 8192.
  writing: 16 prompts (12 English, 4 other languages), production defaults: no effort (Qwen4 high, 3.8 FN medium),
           server sampling (T 1.0, top_p 0.95, top_k 20), max_tokens 8192. Judged blind, pairwise, later.
"""
import json, os, sys

H = os.path.expanduser("$ML_WORK/h2h")
MODEL = "qwen3.8-flash-next-uncensored-orca-radiance"   # both profiles serve under production's name
os.makedirs(f"{H}/requests", exist_ok=True)

aime = []
for part in ("I", "II"):
    for k, line in enumerate(open(os.path.expanduser(f"$ML_EVAL/data/aime2025/aime2025-{part}.jsonl"))):
        p = json.loads(line)
        aime.append({"id": f"aime2025-{part}-{k + 1:02d}", "gold": p["answer"], "request": {
            "model": MODEL, "messages": [{"role": "user", "content": p["question"] +
                "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}],
            "max_tokens": 40000, "temperature": 0.0, "reasoning_effort": "xhigh", "stream": False}})

mmlu = []
L = "ABCDEFGHIJ"
for fn in sorted(os.listdir(f"{H}/data-mmlupro")):
    rows = json.load(open(f"{H}/data-mmlupro/{fn}"))["rows"]
    for r in rows:
        x = r["row"]
        opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(x["options"]))
        q = (f"The following is a multiple-choice question about {x['category']}.\n\n{x['question']}\n\n{opts}\n\n"
             "Think it through, then finish with a line of the form \"Answer: X\", where X is the letter of the "
             "correct option.")
        mmlu.append({"id": f"mmlupro-{x['question_id']}", "gold": x["answer"], "category": x["category"],
                     "request": {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 8192,
                                 "temperature": 0.0, "reasoning_effort": "low", "stream": False}})

WRITING = [
    ("story", "Write a short story (about 400 words) about a lighthouse keeper who finds a message that was meant for someone else."),
    ("sonnet", "Write a sonnet about Melbourne's trams on a cold winter morning."),
    ("explain-kid", "Explain to a curious 12-year-old how vaccines train the immune system. Keep it accurate but friendly."),
    ("email-decline", "Write a professional email declining a vendor's proposal while keeping the door open for future work. The vendor is a small design agency we liked working with."),
    ("summary-4day", "Summarize the main arguments for and against a four-day work week in about 150 words, balanced and neutral."),
    ("tech-hashmap", "Explain how a hash map handles collisions. Compare separate chaining and open addressing, with their trade-offs, for a junior developer."),
    ("oped-bikes", "Write a 300-word op-ed arguing that cities should prioritise protected bike lanes over new car parking."),
    ("travel-kyoto", "Plan a 3-day trip to Kyoto for a first-time visitor on a modest budget. Be specific about what to do each day."),
    ("dialogue", "Write a scene, mostly dialogue, in which two old friends reconcile after a falling-out years ago over a business they started together."),
    ("product", "Write a product description (about 120 words) for a handmade ceramic coffee mug from a small studio."),
    ("toast", "Write a short, funny toast for my best friend's 40th birthday. He loves cycling and is famously bad at cooking."),
    ("history-compare", "Compare the leadership styles of Abraham Lincoln and Winston Churchill during wartime, in about 300 words."),
    ("de-email", "Schreibe eine kurze, freundliche E-Mail an meinen Vermieter: Die Heizung in meiner Wohnung funktioniert seit drei Tagen nicht, und ich bitte um einen Reparaturtermin."),
    ("es-inflation", "Explica en español, con un tono sencillo, qué es la inflación y cómo afecta a los ahorros de una familia."),
    ("zh-autumn", "请用中文写一段关于秋天的短文（约200字），要有画面感。"),
    ("ja-translate", "Translate the following paragraph into natural Japanese:\n\nThe small bookshop on the corner has been open for forty years. Its owner still writes every recommendation by hand, and regulars say that the handwritten cards are the reason they keep coming back, even though the big stores downtown are cheaper."),
]
writing = [{"id": f"writing-{k:02d}-{name}", "request": {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": 8192, "stream": False}} for k, (name, text) in enumerate(WRITING, 1)]

for name, rows in (("aime", aime), ("mmlu", mmlu), ("writing", writing)):
    with open(f"{H}/requests/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))
