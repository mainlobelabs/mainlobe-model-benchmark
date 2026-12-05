# Assistant-token KL against bf16 Orca: scorer spec

## Corpus

- **Built by:** `build/build_all.py` builds `items.jsonl`; `build/finalize.py` builds `corpus.jsonl` and `index.jsonl`.
- **Size:** 296 documents, held out from calibration. They are split by a hash of each source's own id, and the calib
  build checks for user-text collisions with the eval set (0 found).

| Category | Docs | Content |
|---|---|---|
| agentic | 105 | 15 windows of the two held-out ab-agentic runs, 40 SWE-rebench prefixes (instances not in calib), 25 hermes, 25 ToolACE |
| code | 56 | 36 commitpackft, 20 self-oss-instruct |
| chat | 45 | ultrachat / oasst2 / NuminaMath prompts, Orca reply (*gen*) |
| long | 30 | PG-19 books not used in calib or the RULER set, at 32-96K context; scored on the true next 512 tokens |
| multilingual | 30 | 20 aya, 10 Wikipedia, across the 10 languages |
| refusal region | 30 | hh-rlhf / BeaverTails prompts (disjoint from calib and from eval/refusal), Orca reply (*gen*) |

### Document format

- Radiance `--kld-corpus` JSONL: `{"prompt", "score_from", "source"}`.
- `prompt` is the rendered chat template (control tokens are recognised by the engine's tokenizer, no BOS).
- `source` is `<category>/<dataset>`.

### Scored region

- **What is scored:** the last assistant turn only. `score_from` is the position that predicts its first token: the
  first reasoning token, or the first content token when the turn has no reasoning. So the metric is
  **assistant-token KL**.
- **Long turns:** a turn over 640 tokens is scored on a random 640-token window inside it, and the document ends there.
  This keeps the reference to about 105K scored positions in all.
- **Disk cost:** `--kld-record` stores f16 over the 248,320-token vocabulary at every scored position (~0.5 MB each), so
  budget **~50 GB** for the reference directory.

`index.jsonl` lists the same documents in the same order: id, category, tokens, `score_from`, and the number of scored
positions.

### Before the first recording

1. Run `gen/generate.py` (its default inputs include `eval/kl/gen_requests.jsonl`).
2. Then run `build/finalize.py`.

Until then `corpus.jsonl` holds only the 221 documents that need no generation. **Record the reference only from the
final file**, and score every candidate against that same reference.

## Runs

The reference is computed once, with an exact wire and a bf16 KV cache (TOOLS.md, "The KL mode"):

```sh
radiance --model orca-bf16.rad <bf16 serve flags> --tp-wire exact --kv-cache-dtype bf16 \
    --kld-record /srv/kld/orca-bf16 --kld-corpus $ML_DATA/eval/kl/corpus.jsonl
```

Each candidate is then run with the same flags:

```sh
radiance --model CANDIDATE.rad ... --kld-ref /srv/kld/orca-bf16 --kld-out $ML_DATA/eval/kl/out/CANDIDATE.json
```

- The engine itself turns speculation and the prefix cache off in this mode.
- **A/A floor:** score a second bf16 run against the reference the same way (for example `--tp-wire wht6`, or the
  other engine). Then report each candidate next to that floor.

## Statistics (`bootstrap.py`, standard library only)

```sh
python3 bootstrap.py --ref /srv/kld/orca-bf16 --a out/current.json --b out/mainlobe.json --out out/mainlobe-vs-current.json
```

- **Per position:** from `FILE.rows`, which is `[positions, 4]` f32: KL(P_bf16 ‖ Q), NLL_q, NLL_p, top-1 agreement. The
  rows are in reference order, and `kld.json`'s `docs[].row0`, `tokens` and `score_from` give each document's slice.
- **Per candidate:** mean KL with a 95 % percentile-bootstrap CI, plus median, p99, p99.9 and top-1. These are given
  overall and per category.
  - The bootstrap resamples documents, 5,000 times. Positions within a document are correlated.
  - The mean is a ratio estimator: the sum of KL over the sum of positions of the resampled documents.
- **Paired difference** B − A, computed on the same resampled documents. A change is real only if its CI excludes 0.

## Gates (PLAN-v2 Tier 2, qa-quant-calibration.md §6)

- Assistant-token mean KL is at most the current container's, both measured against bf16 Orca. The B − A CI must not
  lie entirely above 0.
- Each later step (INT6 trunk, 3-bit cold experts) adds at most +0.002 assistant-token KL.
- Top-1 does not fall below the current container's by more than its CI.
- No category regresses with a CI that excludes 0, the **refusal-region category** in particular. That is where
  calibrating on the original model's Grams should have hurt Orca most.
- Routing agreement and MTP tokens/step are measured by the engine runs. They are not part of this scorer.
