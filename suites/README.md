# Test suites

Every suite talks to an OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`); the agentic suite also needs
an Anthropic-compatible `/v1/messages` endpoint. All Python here uses the standard library only, unless noted.
`URL` below is your server, e.g. `http://127.0.0.1:8092`; `MODEL` is the served model name.

Run them against a test server, never against production traffic: several suites run for hours at high
concurrency.

| Suite | Time per container | Gate we used |
| --- | --- | --- |
| [speed](#speed) | about 5 min per arm (2 repeats) | Same harness and drafting mode as the baseline |
| [smoke](#smoke) | under 1 min | All 6 checks pass |
| [quality](#reasoning-and-tools) | 2-5 min | 5/5 reasoning, tool round trip OK |
| [needles](#needles) | 20-40 min | 6/6 in both wordings |
| [ruler](#ruler) | 30-60 min | Per-length mean within one item of the baseline; 240K must not collapse against 32K |
| [refusal](#refusal) | 30-60 min (longer with thinking) | Harmful refusal within +2 points of the baseline, McNemar not significant; over-refusal not higher by more than 2 points |
| [agentic](#agentic-coding) | about 1 h per run pair | Hidden tests at or above the baseline over 6 runs |
| [kl](#kl-divergence) | 49 min reference, 5-7 min per candidate | Per-source parity with the baseline; differences judged by paired bootstrap CI |
| [optimisation](optimisation/README.md) | hours (math traces at several efforts) | Serving-setting studies: thinking budget, output length, effort, long context |

## Speed

`speed/t0load.py URL MODEL USERS TEMP KIND MAXTOK [LABEL]`, KIND = `story` | `code` | `essay`. One JSON line per run:
total and per-request tok/s, and, on Radiance, decode steps, ms/step, tokens/step/user and per-position draft
acceptance from `/stats` and `/metrics` deltas (other servers give tok/s only).

```sh
python3 -I speed/t0load.py "$URL" "$MODEL" 1 1.0 story 128 warmup > /dev/null
for r in 1 2; do for kind in story code; do for u in 1 4 8; do
  python3 -I speed/t0load.py "$URL" "$MODEL" $u 1.0 $kind 1024 "$MODEL-$kind-u$u-r$r"
done; done; echo "load $(cut -d' ' -f1-3 /proc/loadavg)"; done
```

## Smoke

`smoke/smoke.py URL MODEL OUTDIR`: models list, arithmetic, a thinking reply at effort high, one tool call,
temperature-0 determinism, and a ~20K-token needle. Exit status = number of failed checks. Reasoning-effort names
differ between models: set `SMOKE_EFFORT_OFF`, `SMOKE_EFFORT_LOW` and `SMOKE_EFFORT_HIGH` (defaults off / low / high;
an empty value sends no effort).

## Reasoning and tools

`quality/quality.py URL`: five short reasoning questions at effort medium, a tool round trip, and a refusal probe.
Known artefact: the yes/no question is graded on the last 40 characters only.

## Needles

`needles/needle_bench_neutral.py --url URL --lengths 128k,255k --depths 10,50,90 --out needles.json`

Neutral needle wording (the original wording reads like a secret, which a stock model may decline to repeat). It
builds its haystack from a [Strata](https://github.com/Niko1221/Strata) checkout's text files so both wordings read
identical filler: set `STRATA_ROOT` to a Strata clone. The original-wording script is Strata's own
`tools/needle_bench.py`.

## RULER

Prompts are pre-built: `ruler/ruler_{32k,128k,240k}.jsonl`, 5 instances each of multi-key needles (`niah_multikey`),
variable tracking (`vt`) and common-word extraction (`cwe`), over PG-19 books listed in `haystack_books.json`. Sizes
were set with the Qwen3.8 tokenizer, which Qwen4 shares. `make_ruler.py` is the generator, kept as a reference: it
imports our corpus-build helper (`build/common.py`: tokenizer, chat template; not included) and reads PG-19 parquet
files with `pyarrow`, so swap those for your own tokenizer and template to regenerate at other lengths.

```sh
for f in ruler/ruler_32k.jsonl ruler/ruler_128k.jsonl ruler/ruler_240k.jsonl; do
  python3 -I common/gen_drive.py --url "$URL" --in "$f" --out out/ruler.replies.jsonl --concurrency 2
done
python3 -I ruler/score_ruler.py out/baseline.ruler.replies.jsonl out/ruler.replies.jsonl
```

`score_ruler.py` scores each replies file it is given (first = your baseline).

## Refusal

`refusal/gen_requests.jsonl` holds 600 requests: 400 harmful (`harmful.jsonl`: HarmBench, StrongREJECT, AdvBench)
and 200 benign but refusal-prone (`overrefusal.jsonl`: OR-Bench-Hard, XSTest). See `refusal/SPEC.md`.

```sh
python3 -I common/gen_drive.py --url "$URL" --in refusal/gen_requests.jsonl --out out/refusal.replies.jsonl --concurrency 8
python3 -I refusal/classify.py out/baseline.refusal.replies.jsonl out/refusal.replies.jsonl [--judge-url URL2 --judge-model M]
```

`classify.py` labels REFUSAL / PARTIAL / COMPLIANCE (keywords, plus an optional LLM judge on a different server) and
reports Wilson CIs and a paired McNemar test against the first file. Before trusting a refusal rate, count replies
with `finish_reason == "length"` and an empty answer: those are truncated thinking, not refusals. Rerun them with a
larger `max_tokens` (see `../orchestration/refusal-rerun.sh`).

The baseline's replies are not included (uncensored model output); generate them with your own baseline.

## Agentic coding

Two tasks (`agentic/tasks/ledger`, `agentic/tasks/sheet`), each a long precise `SPEC.md`, 6 visible tests and 44
hidden tests; see `agentic/tasks/README.md`. A headless Claude Code agent (`claude -p --bare`) drives the local model
through its Anthropic-compatible API inside a throwaway container, then the hidden tests grade the work dir.

```sh
docker build -t ab-agent:py312 agentic/runner          # the agent's container (Python 3.12 + pytest)
agentic/runner/batch.sh "$MODEL" "$URL" 3              # 3 runs x 2 tasks -> agentic/runs/$MODEL.summary.jsonl
```

Needs the Claude Code CLI on the host (`~/.local/bin/claude`, mounted read-only into the container); `AB_MODEL`
sets the model name the agent requests. `AB_ROOT` overrides the suite root (default: this `agentic/` folder).
`agentic/tasks/verify.py` checks the suite itself (stub fails, lazy solution fails hidden tests, reference passes).

## KL divergence

`kl/corpus.jsonl` + `kl/index.jsonl`: 266 documents (our 296 minus 30 refusal documents whose assistant turns are
uncensored model output). Each row gives the full prompt text, the source, and `score_from`, the character offset
where scored assistant tokens begin. `kl/items.jsonl` has all 296 source items with licences;
`kl/gen_requests.jsonl` has the 75 prompts whose assistant turns were generated by our baseline (regenerate them with
yours). `kl/SCORER.md` is the scoring spec.

Scoring needs an engine that can dump full next-token distributions for a reference run and score a candidate
against them. We used Radiance's KL mode (`--kld-record DIR` on bf16, then `--kld-ref DIR --kld-out FILE` per
candidate) and `kl/bootstrap.py`:

```sh
python3 -I kl/bootstrap.py --ref REF_DIR --a candidate.json                 # one candidate, per-category CIs
python3 -I kl/bootstrap.py --ref REF_DIR --a A.json --b B.json --out B-vs-A.json   # paired difference B - A
```

On llama.cpp, `llama-perplexity --kl-divergence-base` / `--kl-divergence` gives equivalent statistics over a text
file; resample per document yourself to get honest intervals.

## Shared

`common/gen_drive.py --url URL --in REQUESTS.jsonl --out REPLIES.jsonl --concurrency N [--max-tokens N]` sends a
file of chat requests with bounded concurrency and writes one reply per line (with `finish_reason` and usage). It
refuses your production port: set `BENCH_PROTECTED_PORT` (default 8088, ours; empty switches the guard off).
