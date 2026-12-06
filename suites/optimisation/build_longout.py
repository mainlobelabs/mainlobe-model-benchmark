#!/usr/bin/env python3
"""build_longout.py -- long-output tasks (item 2: "extend output tokens"), 2026-12-06.

Five tasks that need 10-40K answer tokens, at effort low and high (the default), max_tokens 131072 (Qwen's stated
answer ceiling), server thinking budget (32768). Scored by longout_score.py: length achieved vs asked, finish reason,
tail repetition, JSON validity / record count, and whether the code's own tests pass.
usage: python -I build_longout.py OUT.jsonl
"""
import json, os, sys
import pyarrow.parquet as pq

MODEL = "qwen3.8-flash-next-uncensored-orca-radiance"
PG = os.path.expandvars("$ML_DATA/_dl/pg19/data/test-00000-of-00001-29a571947c0b5ccc.parquet")
t = pq.read_table(PG).column("text").to_pylist()
book = t[3]
start = book.find("\n\n", len(book) // 3)
passage = book[start:start + 26000].strip()          # ~6-7K tokens of public-domain prose

TASKS = [
    ("story", "Write a complete novella of at least 15,000 words: a slow-burn mystery set in a remote Tasmanian "
              "fishing town in 1962. Give it chapters with titles, at least six named characters, and a resolution "
              "that pays off clues planted in the early chapters. Write the whole thing; do not summarise or skip.", 15000),
    ("manual", "Write a comprehensive operations manual (at least 12,000 words) for a small regional water-treatment "
               "plant: intake, coagulation, flocculation, sedimentation, filtration, disinfection, sludge handling, "
               "lab testing, SCADA alarms, maintenance schedules, safety and incident response. Use numbered sections "
               "and tables in Markdown. Be specific and complete; do not skip sections.", 12000),
    ("code", "Write a single-file Python 3.12 program (standard library only) implementing a small SQL engine: "
             "CREATE TABLE, INSERT, SELECT with WHERE / ORDER BY / LIMIT / GROUP BY with COUNT, SUM, AVG, MIN, MAX, "
             "inner JOIN, UPDATE and DELETE, over in-memory tables, with a tokenizer, a recursive-descent parser and an "
             "executor. Aim for at least 1,200 lines including docstrings. End the file with a unittest suite of at "
             "least 40 tests that runs under `python file.py`. Output only the code in one ```python block.", 0),
    ("json", "Output a JSON array of exactly 400 objects describing fictional public libraries. Each object has: "
             "id (1-400), name, suburb, state (an Australian state code), opened (year), branches (int), "
             "collection_size (int), wifi (bool), and services (a list of 2-5 strings). Every name must be distinct. "
             "Output only the JSON array, nothing else.", 0),
    ("translate", "Translate the following passage into natural, literary French. Translate all of it, paragraph by "
                  "paragraph, without omissions or commentary.\n\n" + passage, 0),
]


def main():
    outp = sys.argv[1]
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as f:
        for effort in ("low", "high"):
            for name, prompt, words in TASKS:
                req = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 131072,
                       "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1, "reasoning_effort": effort,
                       "stream": False}
                f.write(json.dumps({"id": f"longout-{name}-{effort}", "task": name, "effort": effort,
                                    "target_words": words, "src_chars": len(passage) if name == "translate" else 0,
                                    "request": req}, ensure_ascii=False) + "\n")
    print(f"{2 * len(TASKS)} requests -> {outp}; passage {len(passage)} chars")


if __name__ == "__main__":
    main()
