# Head-to-head quality: Qwen4-35B-A3B abl-w5gptq (production) vs Qwen3.8-Flash-Next r0i6g (previous production)

Window 2026-12-06 05:05:49-05:56:33 (production down 51 min). **Bottom line.** On answer quality Qwen4 is level with 3.8 FN on maths and knowledge, and close on writing. 3.8 FN
keeps a small edge on knowledge (law) and on German and Spanish writing. Qwen4's one real weakness is overthinking at its
default effort (high): 3 of 16 writing replies ran out of tokens, one of them in a repetition loop. Qwen4 is much
faster: +26-39 % on story and +16-22 % on code at the same power on the same day. It finished the same tests in under
half the time.

## Setup

- **Servers.** Both models ran through production's own launcher (`deploy/fork/radiance-model-up.sh`) on the test
  port :8092, each in its production profile.
  - Qwen4: image radiance-mainlobe:q4m2-2a9301fe, container abl-w5gptq, adaptive draft depth, expert prefetch off,
    default effort high.
  - 3.8 FN: image radiance-mainlobe:next, container mainlobe-r0i6g, depth 3, default effort medium, live-KV admission.
  - Both: cards at 210 W, tp 2, fp8 KV, 8 sequences, thinking budget 32768.
- **Requests.** Identical for both, 8 at a time, sent by gen_drive.py. Built by `scripts/build_requests.py`.

| Test | Items | Settings | Scoring |
|---|---|---|---|
| AIME 2025 I+II | 30 | greedy, effort xhigh, max_tokens 40000 | the last `\boxed{}` in the answer, as an integer |
| MMLU-Pro | 280: the first 20 test rows in each of the 14 categories | greedy, effort low, 10 options A-J, max_tokens 8192 | the last `Answer: X` |
| Writing | 16 prompts: 12 English, plus German, Spanish, Chinese and Japanese | production defaults: no effort sent, T 1.0, top_p 0.95, top_k 20, max_tokens 8192 | blind pairwise judgement by a Claude judge, run twice with the order swapped |
| Speed | story and code at 1/4/8 users, 2 repeats | each model's production flags, back to back | tok/s |

## Results

| Test | Qwen4 abl-w5gptq | 3.8 FN r0i6g | Paired |
|---|---|---|---|
| AIME 2025 | 27/30 (90.0 %) | 28/30 (93.3 %) | both 25, only Qwen4 2, only 3.8 FN 3; sign test p = 1.0 |
| AIME mean completion tokens | 9,366 | 13,935 (1 hit the cap) | |
| MMLU-Pro | 230/280 (82.1 %) | 235/280 (83.9 %) | both 216, only Qwen4 14, only 3.8 FN 19; p = 0.49 |
| MMLU-Pro replies cut at 8192 | 6 | 5 | |
| Writing, all 16 | 3 wins | 7 wins | 6 ties; mean score 6.12 vs 7.06 |
| Writing, the 13 Qwen4 completed | 3 wins | 4 wins | 6 ties; mean score 7.27 vs 7.42 |
| Writing replies completed | 13/16 | 16/16 | |

**MMLU-Pro per category** (Qwen4 / 3.8 FN, out of 20 each):

| Category | Qwen4 | 3.8 FN |
|---|---|---|
| biology | 19 | 18 |
| business | 16 | 17 |
| chemistry | 16 | 16 |
| computer science | 18 | 18 |
| economics | 18 | 18 |
| engineering | 17 | 17 |
| health | 18 | 18 |
| history | 14 | 14 |
| law | 12 | 16 |
| math | 19 | 19 |
| other | 13 | 13 |
| philosophy | 16 | 15 |
| physics | 18 | 20 |
| psychology | 16 | 16 |

**Writing, per prompt.** A model wins only when both judging passes pick it; otherwise the prompt is a tie.
- **Qwen4 won:**
  - the short story;
  - the decline email;
  - the bike-lane op-ed.
- **3.8 FN won:**
  - the German email, where Qwen4 invented a hot-water fault and slipped on grammar;
  - the Spanish inflation explainer, where Qwen4 slipped on grammar ("los deudas") and used the wrong term;
  - the Lincoln-Churchill comparison, where Qwen4 made factual errors ("token" military experience, "mercy toward
    France in 1940");
  - the dialogue scene;
  - the three prompts where Qwen4 failed.
- **Ties:**
  - the vaccine explainer;
  - the four-day week summary;
  - the hash map explainer;
  - the mug description;
  - the toast;
  - the Chinese autumn piece.

**Qwen4's three failures.** All came at its default effort, high.
- **The sonnet:** empty, still deliberating at 8192 tokens (26K characters of reasoning).
- **The Kyoto plan:** cut off after 872 characters.
- **The Japanese translation:** empty. The reasoning fell into a repetition loop ("despite despite ...", 61K
  characters).

That loop is the only one in 652 replies across both models; a trigram check over every AIME, MMLU-Pro and writing
reply found no other. 3.8 FN, at medium, completed all 16. Qwen4 spent 43.9K tokens on writing against 3.8 FN's
17.6K.

**Judge bias.** The first judging pass favoured the second-shown answer in 12 of 13 decisive prompts, and the swapped
pass favoured the first-shown in 11 of 12. Only the combined, order-controlled verdict above is meaningful.

## Elapsed time

| | Qwen4 abl-w5gptq | 3.8 FN r0i6g |
|---|---|---|
| Server load to /health | 31 s (warm page cache) | 703 s (121 GB read cold) |
| AIME (30) | 5.9 min, 281K tokens | 11.5 min, 418K tokens |
| MMLU-Pro (280) | 3.7 min, 202K tokens | 9.3 min, 284K tokens |
| Writing (16) | 1.0 min, 44K tokens | 0.6 min, 18K tokens |
| All three tests | 10.6 min (527K tokens, ~830 tok/s) | 21.4 min (720K tokens, ~560 tok/s) |
| Its whole block, including load | 11.2 min (05:05:49-05:17:03) | 33.3 min (05:17:03-05:50:18) |
| Speed arm, including load | 1.9 min | 3.5 min |

- On AIME + MMLU-Pro, Qwen4 needed 9.6 min against 20.8 min: 2.2x faster end to end. It used 31 % fewer tokens and
  decoded about 1.5x faster at 8 in flight.
- Production was down 50.7 min for the whole window.

## Same-day speed (210 W, load 11-25, tok/s at 1 / 4 / 8 users)

| | 3.8 FN (production flags) | Qwen4 (deployed flags) | Qwen4 vs 3.8 FN |
|---|---|---|---|
| story | 148 / 420 / 637 | 201 / 561 / 882 | +36 / +34 / +39 % |
| code | 226 / 565 / 877 | 263 / 690 / 1071 | +16 / +22 / +22 % |

- 3.8 FN's story u1 is noisy: 136 at load 25, 160 at load 15. Against the quieter repeat Qwen4 is +26 %.
- Full table: notes/session/h2h-speed.compare.md.

## Caveats

- **Sample sizes.** n is 30 for AIME, 280 for MMLU-Pro and 16 for writing, with one judge model. The AIME and
  MMLU-Pro differences are well within noise.
- **What is not measured.** Long agent sessions are covered by the earlier gates (263 vs 263/264). Broader knowledge
  beyond MMLU-Pro and chat over many turns are not covered.
- **Effort is not like for like in writing.** Qwen4's high against 3.8 FN's medium is each model's production
  default, i.e. what users get.

## Possible fixes for the overthinking (not tested)

- Default to low effort for requests that name none.
- Lower `--thinking-token-budget` below 32768.
- A mild repetition or presence penalty default.

Each could be checked with the writing set plus AIME, in a ~20-minute window.

## Files

- `requests/`: aime.jsonl, mmlu.jsonl, writing.jsonl.
- `results/<label>/`: replies, server logs, launcher commands.
- Grading:
  - `results/grade-qwen4-abl-w5gptq-vs-r0i6g-38fn.json`;
  - `results/writing-judgement.json` and `writing-judgement-swapped.json`, the two blind passes;
  - `results/writing-key*.json`, the unblinding keys;
  - `results/writing-combined.json`.
- Scripts: `scripts/build_requests.py`, `scripts/grade.py`, `scripts/blind_pairs.py`.
- Window step `h2h` in `scripts/session.sh`. Queue: `logs/session.queue.h2h`.
