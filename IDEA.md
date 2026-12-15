# ColdCap — train only on cold porridge

## Motivation

A reasoning model wastes tokens in two very different situations:

- on questions it **cannot** reliably solve, where the long thinking is the search for the
  answer — cutting it cuts the finding;
- on questions it **reliably** solves, where some answers go straight to the point and others
  wander for hundreds of tokens before saying the same thing.

Only the second kind of length is pure waste. So instead of penalising length everywhere and
hoping accuracy survives, ColdCap shortens the model **only where shortening is safe**, and
measures as it goes whether it still is.

The idea is carried over from my earlier pretraining test ([NoCap-Test, Smart
Filtering](https://github.com/vbtronic/NoCap-Test/blob/main/IDEA.md)): there a *Goldilocks*
filter trained only on sequences that were neither too easy nor too hard, and the main lesson
was that savings only come from compute that is never spent (masking a token still pays for its
forward and backward). Here the porridge is turned around: we do **not** want the middle.

**Why "ColdCap".** In *Goldilocks and the Three Bears* the girl tastes three bowls of porridge —
too hot, too cold, and *just right* — and picks the middle one. A Goldilocks filter does the same
with training data. ColdCap deliberately picks the **cold** bowl instead: not the *hot* questions
the model is still struggling with (where shortening hurts), and not the *icy* ones that are
already as short as they get (nothing to learn) — only the cold ones, solved reliably but with
thinking to spare. The *Cap* is a nod to the test's family of names (ThinkingCap, BottleCap, NoCap).

## Method

GRPO with LoRA on Qwen3-0.6B, thinking on, sampling exactly as in the evaluation
(T = 0.6, top-p 0.95, top-k 20). Training data: three of the four suggested sets (GSM8K,
CommonsenseQA, ARC Easy); none of the evaluation benchmarks. Skywork-OR1 is left out: for a
0.6B model it is hot porridge almost everywhere (0 of 10 validation problems solved in the
first test run), so it would only burn full-length generations — early ejection at the level
of a whole dataset.

### 1. Porridge temperature of a prompt

For every prompt, G = 6 answers are generated and graded:

| temperature | rule | what we do |
|---|---|---|
| **hot** | pass rate < 0.75 (hard *and* middle) | skip — shortening here costs accuracy |
| **icy** | all correct and lengths within 10 % of each other | skip — group advantages ≈ 0, no signal |
| **cold** | reliably correct, but some answers ramble | **train** |

### 2. Reward relative to the shortest correct answer

- correct: `1 + α · L_ref / L`, where `L_ref` is the shortest correct answer ever seen for this
  prompt (in this group or before) — the best answer earns `1 + α`;
- wrong or cut off by the cap: `−β`.

Advantages are group-relative but **not divided by the group's std** (as in Dr. GRPO), loss is
token-normalised, one on-policy update per step, with a KL anchor to the base model
(`--kl 0.04`, the LoRA switched off for the reference pass, no second copy of the model).
Dividing by the std was the root cause of the first two collapses: in a group where every
answer is right, a 10 % spread in length gets the same ±1 push as a 3× spread, and `α`
cancels out — the controller could not slow the length pressure at all.

Two guards, added after the first full run collapsed (see Results):

- **a correct answer must reason**: during training, a reply counts as correct only if its
  `<think>` block holds real reasoning (≥ 8 words besides any "Final answer" line). The
  evaluation does not check this, but the rules require the model to think before answering —
  and without the guard, thinking nothing is the cheapest way to collect the length reward;
- **a floor**: `L_ref` never goes below 25 % of the shortest correct answer first seen for the
  prompt, so once an answer is that tight, being even shorter earns nothing.

### 3. Early ejection — compute never spent

- **before generation**: prompts already known to be hot or icy are skipped (re-tested with
  10 % probability, since the model changes); an unknown prompt gets the evaluation's own
  4096-token cap, so a long but correct answer is never mistaken for a wrong one;
- **during generation**: a known prompt may generate at most `2 × L_min` tokens — a longer answer
  could not earn a positive advantage anyway — but never less than `2 ×` the floor, or a lucky
  short answer would ratchet the cap down until sane answers are cut off and count as wrong;
- **before backward**: sequences with zero advantage are dropped.

Cold prompts are also **replayed**: half of every generation pool returns to prompts already
known to be cold (least recently seen first). They are capped at `2 × L_min`, so they are
cheap, and almost every one of them yields a useful group. A prompt keeps coming back until
the model answers it tightly every time — it turns icy and drops out on its own. The other
half explores prompts not seen yet, to find new cold ones.

### 4. Adaptive controller

Every 10 steps the same 300 validation questions (100 per source, held out from the training
sets, 2 fixed seeds each) are answered by the current policy on the same rollout GPU on which
the base model was measured. Base and policy answers are **paired** by question and seed and
scored the way the benchmarks are: every source counts the same, tokens saved is a geometric
mean over sources. Pairs on which the base model ran to the token cap are left out of both
numbers and reported apart (see *Validation ≠ benchmarks* below). The controller compares with
the target ratio of the test — at most **0.2 accuracy points per 1 % of tokens saved** (+ a
noise margin) — and no single source may lose more than 3 points:

- within budget → increase `α` (push for shorter), relax `β`;
- over budget → decrease `α`, increase `β` (wrong answers cost more);
- replies that stop reasoning (under 95 % of the base model's share of real `<think>` blocks)
  count as over budget whatever the accuracy: the linear budget alone allowed a model that
  saved 99 % of tokens by not thinking and lost 18 points.

An over-budget validation also **rolls training back** to the last checkpoint inside the budget
(LoRA weights restored, optimizer moments reset): lowering `α` does not undo a collapse that has
already happened. After three rollbacks training stops; the last good checkpoint is the result.

Each validation saves a checkpoint, so one run yields the whole length/accuracy curve.

### 5. Hardware-aware measurement

Training runs on one GPU and vLLM rollouts on another; the two may be different cards and pick
their precision independently (bf16 where supported, fp16 on a T4). Because the same seed gives
different text on different cards/dtypes, every evaluation records its card and dtype, and
`eval_pair.py` always scores the base model on the **same setup** as the candidate (cached per
setup). Comparing across setups is still allowed and labelled; comparing the base model with
itself on two setups is an A/A calibration of the hardware effect.

## Results

**Benchmarks** (full evaluation: 2759 questions × 8 samples, base model and LoRA both on a
Tesla T4, fp16, Triton attention; `compare.py`, 95 % CIs):

| checkpoint | tokens saved | accuracy change | SVAMP | BFCL | MBPP+ | IFEval |
|---|---|---|---|---|---|---|
| run 1 ckpt-20 | **42.7 %** [41.5, 43.9] | **−2.70 pp** [−3.34, −2.01] | 61 % / −5.9 | 27–30 % / −1.3 to −4.5 | 44 % / −2.8 | 32 % / +0.2 |
| run 1 ckpt-10 | 22.9 % [21.6, 24.1] | −1.21 pp [−1.75, −0.59] | 35 % / −1.4 | 13–16 % / +0.2 to −2.1 | 23 % / −1.9 | 17 % / −0.7 |
| run 3 ckpt-20 | 13.8 % [12.5, 15.0] | −0.38 pp [−0.93, +0.22] | 23 % / −0.4 | 8–12 % / −0.1 to −0.8 | 8 % / −0.4 | 13 % / −0.3 |

(per benchmark: tokens saved / accuracy change in pp). The budget the controller aims for,
0.2 points per 1 % saved, would allow −8.5 pp at this saving.

**Run 1 ckpt-20 is the submitted checkpoint.** The test's guide for a good result is a
shortening of more than 20 % that gives up no more than about 0.2 accuracy points per 1 % of
tokens saved. Run 1 ckpt-20 saves 42.7 % for −2.70 pp, about a third of the −8.5 pp the guide
allows; run 1 ckpt-10 (22.9 % / −1.21 pp of 4.6 allowed) also meets it. Run 3 ckpt-20 is the
cautious end of the curve: its accuracy change cannot be told from zero, but at 13.8 % it
shortens by less than 20 %. The three checkpoints are sent as points on the length–accuracy
curve; run 1 ckpt-20 still thinks on every benchmark (a `<think>` block of 20+ tokens in
99.9–100 % of replies, as the base model) and loses most on SVAMP (−5.9 pp), least on IFEval
(+0.2 pp).

**Validation during training.** The controller needs a signal every 10 steps, and a benchmark
run takes ~11 h on a T4, so training is steered by a quick validation on held-out questions of
the training kind. Runs 1–4 used its first, *pooled* version (150 questions × 2 samples, all
tokens and answers pooled), which turned out to be misleading: it counted the base model's
loops on gsm8k as savings and accuracy gains (see *Validation ≠ benchmarks* below). The tables
for runs 1–4 are therefore the record of what the controller saw and why it decided as it did,
**not results**; only the benchmark table above is. Run 5 used the paired validation that
replaced it.

**Run 1** (old pooled validation; no guards, std-scaled advantages; base 0.630 accuracy, 1072 tokens):

| checkpoint | tokens saved | accuracy change | notes |
|---|---|---|---|
| ckpt-10 | 51 % | +11 pp | |
| ckpt-20 | 73 % | +7 pp | full benchmark run done, baseline still missing |
| ckpt-30 | 85 % | +3 pp | 30-question benchmark smoke: 66 % saved, −9 pp |
| ckpt-40 → 400 | ~98 % | −18 pp | collapse: `<think>Final answer: X</think>` |

**Run 2** (old pooled validation; thinking guard, floor, controller thinking rule; still std-scaled; base 0.613, 1075):

| checkpoint | tokens saved | accuracy change | notes |
|---|---|---|---|
| ckpt-10 | 43 % | +11 pp | |
| ckpt-20 | 68 % | +11 pp | |
| ckpt-30 | 83 % | +7 pp | |
| ckpt-35 | 88 % | +1 pp | |
| ckpt-40 → 51 | 95–97 % | −12 to −25 pp | collapse again, controller reacted too late |

**Run 3** (old pooled validation; unscaled advantages, KL anchor 0.04, rollback to the last good
checkpoint; base 0.647, ~1060 tokens):

| checkpoint | tokens saved | accuracy change | notes |
|---|---|---|---|
| ckpt-10 | 30 % | +9 pp | |
| ckpt-20 | 42 % | +9 pp | benchmarks: 13.8 % / −0.38 pp |
| ckpt-30 / 40 | 33 / 34 % | +6 / +8 pp | ckpt-40 partly benchmarked: ~8–19 % saved |
| ckpt-50 | 5 % | −6 pp | over budget, rolled back to ckpt-40 |
| ckpt-55 | 26 % | +7 pp | |

No collapse any more, but no progress after step 20 either.

**Run 4** (run 3 resumed from step 55 with a higher learning rate, `--lr 5e-5`; 17 steps in 5.3 h):

| checkpoint | tokens saved | accuracy change | notes |
|---|---|---|---|
| ckpt-60 | 12 % | −4 pp | over budget, rolled back to ckpt-55 |
| ckpt-70 | −25 % (longer) | −20 pp | over budget, rolled back to ckpt-55 |
| ckpt-72 | 23 % | +5 pp | |

The higher learning rate only made the steps unstable; not benchmarked.

**Paired validation** (the current one: 100 questions per source × 2 samples, paired with the
base model's answers to the same seeds, pairs where the base looped left out, sources
weighted equally). Checked against the benchmarks on the three scored checkpoints:

| checkpoint | val: saved | arc_easy / csqa / gsm8k saved | val: worst source (csqa) | benchmarks |
|---|---|---|---|---|
| run 1 ckpt-20 | 65 % | 55 / 63 / 75 % | −7.0 pp | 42.7 % / −2.70 pp |
| run 1 ckpt-10 | 42 % | 31 / 39 / 53 % | −4.0 pp | 22.9 % / −1.21 pp |
| run 3 ckpt-20 | 32 % | 18 / 34 / 42 % | −1.0 pp | 13.8 % / −0.38 pp |

The saving ranks the checkpoints like the benchmarks do but overstates it 1.5–2.3×. The mean
accuracy change does not: gsm8k, which training draws from, gains 16–23 pp on every
checkpoint, which the benchmarks never see. The worst source's drop ranks them exactly. So the
mean drop now leaves gsm8k out (`--val-drop-exclude`), and no source may lose more than 3 pp.

**Run 5** (from run 3's ckpt-20, `--init-adapter`, judged by the paired validation; base
0.588, 1072 tokens; 45 steps in 10.5 h on 2 × T4):

| checkpoint | val: saved | worst source | notes |
|---|---|---|---|
| ckpt-10 | 28.7 % | 0.0 pp | |
| ckpt-20 | 28.2 % | −6.0 pp (csqa) | over budget, rolled back to ckpt-10 |
| ckpt-30 | 27.8 % | −2.0 pp | |
| ckpt-40 | 21.2 % | 0.0 pp | |
| ckpt-45 | 16.8 % | −2.5 pp | gsm8k now longer than the base |

Run 5 did not improve on its starting point: once the controller held accuracy, the saving
drifted back down. Not scored on the benchmarks.

## What worked, what didn't

- **What the LoRA is.** A behavioural task vector (task arithmetic, Ilharco et al. 2022): a
  low-rank weight delta that changes *how long* the model thinks, not *what* it knows. The
  model can already answer tersely; RL only teaches it to pick that path, which carries little
  information — hence a rank-16 LoRA moves thinking length by half within 10–20 steps.

- **Worked:** cold-porridge training finds the waste fast. Within 10–20 steps the model thinks
  half as long and is *more* accurate on held-out questions of the training kind, likely
  because rambling answers that run into the cap stop being lost.
- **Did not work: guards on the reward alone.** Requiring real reasoning in `<think>` and a
  length floor only delayed the collapse by a few steps. Two things the guards could not reach
  drove it: std-scaled advantages (full length pressure on every group, `α` irrelevant) and no
  anchor to the base model. As the model got shorter, more prompts turned hot and were skipped
  (1138 hot vs 20 cold at the end of run 2), so the last steps trained on ~20 easy prompts
  with nothing holding the rest of the behaviour in place. Fixes now in the code: unscaled
  advantages, KL anchor, floor-aware cap, rollback to the last good checkpoint.
- **Validation ≠ benchmarks.** The validation questions are the training kind (maths, multiple
  choice); the benchmarks add code, function calls and instruction following. On a small
  benchmark smoke, run 1's ckpt-30 lost 9 points while validation said +3: the shortening
  transfers, the accuracy does not always. Earlier checkpoints are the safer picks.
  Worse, the old pooled validation measured mostly **loops**: the base model answers gsm8k in
  2254 tokens on average (70 % of all validation tokens) at 0.51 accuracy, because it often
  runs to the cap. A policy that only stops looping looks like a large saving *and* an accuracy
  gain. Run 3's ckpt-20 showed 42 % saved / +9 pp on validation but 13.8 % on the benchmarks,
  where the base rarely loops (0–3 % of answers, 8 % on MBPP+). The source without loops
  tracked the benchmarks best: arc_easy saved 28 / 53 / 15 % for run 1 ckpt-10 / ckpt-20 /
  run 3 ckpt-20, the benchmarks 23 / 43 / 14 %. Hence the paired validation above.
- **Evaluation is the real cost on a T4.** With Triton attention (FlashInfer fails on the T4)
  a full 8-sample run of one LoRA took 10.9 h, and the base model, which thinks longer, would
  need more than a 12 h Kaggle session. `evaluate.py --resume` now continues a run cut off by
  a session limit from its last whole batch, with identical results.

## Hardware

Kaggle free tier, 2 × NVIDIA T4 (16 GB). Generation is the bottleneck: a benchmark run
(`kaggle/bench.py`) measured ~460 generated tokens/s per T4 with the LoRA (vLLM, Triton
attention; FlashInfer fails on the T4, Flex attention is 2× slower), while one training
step on ~24 k tokens takes ~16 s. So both GPUs generate with vLLM (fp16), and GPU 0 also
trains (fp16 + fp32 LoRA) in the memory vLLM leaves free. Evaluation on one T4 in fp16 with
Triton attention, baseline scored the same way.

## How to run

```bash
python utils/train/prepare_data.py
python utils/eval/benchmarks.py
python train_coldcap.py --out outputs/run1                    # --resume after a disconnect
CUDA_VISIBLE_DEVICES=0 python eval_pair.py --adapter outputs/run1/ckpt-00200 --out runs/run1
```

Kaggle: `kaggle/coldcap.ipynb`.
