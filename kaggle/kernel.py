# Copyright 2026 Viktor Brunclík
# SPDX-License-Identifier: Apache-2.0
"""Kaggle script kernel: clone the repo, install, train ColdCap, evaluate.

Pushed by kaggle/push.py, which fills in MODE and COMMIT below. Everything worth keeping
lands in /kaggle/working (the kernel's Output); the clone, data and caches stay in /tmp.

    smoke   a few real-sized steps: checks every moving part and times a step
    train   the real training run (resumes from RESUME_FROM if given)
    eval    scores the base model (GPU 0) and CHECKPOINT(s) (GPU 1, then both), compares
    bench   rollout tokens/s per attention backend, base vs LoRA, and one trainer step
    val     the training validation only, base vs CHECKPOINT(s): does it rank them like the
            benchmarks? (~1 h for four checkpoints instead of ~10 h each)
"""

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

MODE = "smoke"
COMMIT = "main"
REPO = "https://github.com/vbtronic/ThinkingCap-Test.git"
EXTRA = ""            # extra flags for train_coldcap.py / eval_pair.py
RESUME_FROM = ""      # train: .../outputs/run1 to continue; eval: a folder whose runs/ to finish
CHECKPOINT = ""       # for MODE=eval/val: ckpt names under /kaggle/input, comma-separated
BUDGET_H = ""         # GPU quota left (hours): stop, checkpoint and save before it runs out

# vLLM on a T4 picks FlashInfer attention, which JIT-compiles CUDA code at start-up and fails
# to link on Kaggle ("cannot find -lcuda"). Triton attention needs no compiler. vLLM 0.23 no
# longer reads the variable, so coldcap.hw.vllm_attention() passes it to every LLM(...); the
# stub directory is a last resort. It applies to training *and* evaluation, so the baseline
# and the candidate run the same kernels.
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
# FlashInfer's JIT links with -lcuda, but the image only has the driver's libcuda.so.1 (no
# unversioned name). A symlink in a directory on LIBRARY_PATH makes FlashInfer buildable, so
# MODE=bench can compare it with Triton.
LINKS = Path("/tmp/cudalink")
for found in ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/local/nvidia/lib64/libcuda.so.1",
              "/usr/lib64/libcuda.so.1", "/usr/local/cuda/lib64/stubs/libcuda.so"):
    if os.path.exists(found):
        LINKS.mkdir(parents=True, exist_ok=True)
        if not (LINKS / "libcuda.so").exists():
            (LINKS / "libcuda.so").symlink_to(found)
        os.environ["LIBRARY_PATH"] = ":".join(filter(None, [os.environ.get("LIBRARY_PATH"),
                                                            str(LINKS)]))
        print("libcuda for linking:", found, flush=True)
        break

STARTED = time.time()
# Kaggle discards a session's output when it hits 12 h or the weekly GPU quota runs out, so
# every mode stops early enough to write its results. BUDGET_H is the quota left at push time.
SESSION_H = min(12.0, float(BUDGET_H)) if BUDGET_H else 12.0
WORK = Path("/kaggle/working")
SRC = Path("/tmp/coldcap")
LOGS = WORK / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
failures = []
stopped = []          # stages the session deadline cut short: their output resumes next time


def until_limit(command):
    """Interrupt a command before the session limit; evaluate.py --resume picks it up later."""
    left = int((SESSION_H - 0.4) * 3600 - (time.time() - STARTED))
    return f"timeout --signal=INT --kill-after=120 {max(left, 60)} {command}"


def sh(name, command, env=None, required=True):
    """Run one stage, tee its output to logs/<name>.txt, keep going unless required."""
    print(f"\n===== {name}: {command}", flush=True)
    started = time.time()
    with open(LOGS / f"{name}.txt", "w") as log:
        # Every stage gets a hard deadline: a stuck stage must never hold a session (and the
        # GPU quota) open. The speed check once waited on itself for 11 hours.
        process = subprocess.Popen(until_limit(f"bash -c {shlex.quote(command)}"), shell=True,
                                   cwd=SRC if SRC.exists() else None,
                                   env={**os.environ, **(env or {})}, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = process.wait()
    print(f"===== {name}: exit {code} after {time.time() - started:.0f}s", flush=True)
    if code == 124:
        # `timeout` hit the deadline: planned, not a bug. Kaggle used to report the whole
        # session as failed when an eval was merely cut off with its records saved.
        stopped.append(name)
    elif code:
        failures.append(name)
        if required:
            finish()


def finish():
    status = []
    if failures:
        status.append("FAILED: " + ", ".join(failures))
    if stopped:
        status.append("STOPPED AT DEADLINE (resumable): " + ", ".join(stopped))
    (WORK / "STATUS.txt").write_text("; ".join(status) or "OK")
    print("\nSTATUS:", (WORK / "STATUS.txt").read_text(), flush=True)
    sys.exit(1 if failures else 0)


sh("gpus", "nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv")
sh("clone", f"git clone -q {REPO} {SRC} && cd {SRC} && git checkout -q {COMMIT} && git log --oneline -1")
sh("install", f"{sys.executable} -m pip install -q uv && "
              f"uv pip install --system -q -r requirements.txt && "
              f"{sys.executable} -c 'import torch, vllm, transformers, peft; "
              f"print(torch.__version__, vllm.__version__, transformers.__version__, peft.__version__)'")
sh("data", f"{sys.executable} utils/train/prepare_data.py && {sys.executable} utils/eval/benchmarks.py")
sh("hw", f"{sys.executable} -m coldcap.hw")


def find_checkpoints():
    """CHECKPOINT -> [(run name, adapter folder)]. Names are found under /kaggle/input (attach
    the training kernel with --source) or are absolute paths. A name may carry the source
    kernel in front (coldcap-train3b/ckpt-00040) when several are attached; the run is then
    named coldcap-train3b-ckpt-00040, so it cannot collide with another run's ckpt-00040."""
    checkpoints = []
    for name in filter(None, CHECKPOINT.split(",")):
        where, _, ckpt = name.rpartition("/") if not name.startswith("/") else ("", "", name)
        hits = [Path(name)] if name.startswith("/") else sorted(
            hit.parent for hit in Path("/kaggle/input").rglob(f"{ckpt}/adapter_model.safetensors")
            if not where or where in hit.parent.parts)
        if not hits:
            failures.append(f"checkpoint {name} not found")
            finish()
        label = Path(name).name if name.startswith("/") else name.replace("/", "-")
        checkpoints.append((label, hits[0]))
        print(f"{name}: {hits[0]}", flush=True)
    return checkpoints


out = WORK / "outputs" / "run1"
if MODE in ("smoke", "train") and RESUME_FROM and not out.exists():
    # RESUME_FROM may be the attached kernel's folder or the run folder itself.
    states = sorted(Path(RESUME_FROM).rglob("state.json"))
    if not states:
        failures.append(f"no state.json under {RESUME_FROM}")
        finish()
    sh("resume-copy", f"mkdir -p {out.parent} && cp -r {states[0].parent} {out}")

if MODE == "smoke":
    # Real group size and pool, few steps: every part working, and how long a step takes.
    # The evaluation pipeline has its own mode (eval).
    sh("train", f"{sys.executable} train_coldcap.py --out {out} --resume --steps 3 --eval-every 3 "
                f"--prompts-per-step 8 --group 6 --pool-chunk 16 --max-rounds 2 "
                f"--val-per-source 10 --val-samples 1 {EXTRA}")
elif MODE == "train":
    # Leave 30 min for the last validation, checkpoint and upload of the output.
    left = SESSION_H - (time.time() - STARTED) / 3600 - 0.5
    asked = re.search(r"--hours[ =]([0-9.]+)", EXTRA)
    hours = min(left, float(asked.group(1))) if asked else left
    extra = re.sub(r"--hours[ =][0-9.]+", "", EXTRA)
    sh("train", f"{sys.executable} train_coldcap.py --out {out} --resume --hours {hours:.2f} {extra}")
elif MODE == "speed":
    # Is generation CPU-bound when both GPUs run vLLM at once? (Wait for the two jobs with
    # `wait`, never `pgrep -f evaluate.py`: that matches this shell's own command line.) Same job (SVAMP, 1 sample,
    # the real evaluation settings) on GPU 0 alone, then on both GPUs together.
    job = f"{sys.executable} evaluate.py --benchmarks svamp --samples 1 --dtype float16"
    sh("cpus", "nproc && lscpu | head -20 && free -g", required=False)
    sh("speed-alone", f"{job} --out /tmp/speed/alone",
       env={"CUDA_VISIBLE_DEVICES": "0"}, required=False)
    sh("speed-both", f"(CUDA_VISIBLE_DEVICES=0 {job} --out /tmp/speed/both0 "
                     f"> {LOGS}/speed-both0.txt 2>&1; date +%s >> {LOGS}/speed-both0.txt) & "
                     f"(CUDA_VISIBLE_DEVICES=1 {job} --out /tmp/speed/both1 "
                     f"> {LOGS}/speed-both1.txt 2>&1; date +%s >> {LOGS}/speed-both1.txt) & date +%s; sleep 240; "
                     f"for i in 1 2 3; do top -bn1 | head -25; nvidia-smi --query-gpu=index,"
                     f"utilization.gpu,memory.used --format=csv; sleep 120; done; wait",
       required=False)
    sh("speed-results", f"cp /tmp/speed/*/results.json {WORK}/ 2>/dev/null; "
                        f"for d in /tmp/speed/*; do echo $d; python -c \"import json,sys; "
                        f"r=json.load(open('$d/results.json'))['results']['svamp']; "
                        f"print(r['total_output_tokens'], r['mean_output_tokens'])\"; done",
       required=False)
elif MODE == "bench":
    sh("bench", f"{sys.executable} kaggle/bench.py --out {WORK}/bench.json {EXTRA}")
elif MODE == "eval":
    # GPU 0 scores the base model, GPU 1 the checkpoints (see find_checkpoints); once the
    # base is done GPU 0 takes checkpoints from the same queue. Then each is compared.
    checkpoints = find_checkpoints()
    base_root = f"--base-root {WORK}/runs/base {EXTRA}"
    if RESUME_FROM:
        # Runs an earlier session cut off: their records.jsonl are continued, not redone.
        # A base/<setup>/records.jsonl marks the runs folder (kernel output or a dataset).
        found = sorted(r.parent.parent for r in Path(RESUME_FROM).rglob("base/*/records.jsonl"))
        if not found:
            failures.append(f"no base/*/records.jsonl under {RESUME_FROM}")
            finish()
        sh("resume-copy", f"mkdir -p {WORK}/runs && cp -rn {found[0].parent}/. {WORK}/runs/ && "
                          f"find {WORK}/runs -name records.jsonl | xargs wc -l")
    queue = list(checkpoints)
    lock = threading.Lock()

    def score_checkpoints(gpu):
        """Take checkpoints off the shared queue until it is empty or time runs short."""
        while True:
            with lock:
                if not queue:
                    return
                name, path = queue.pop(0)
            if (WORK / "runs" / name / "results.json").exists():
                print(f"===== eval-{name}: already scored in an earlier session", flush=True)
                continue
            # Not worth starting with little time left; an unfinished one resumes next session.
            if time.time() - STARTED > (SESSION_H - 1.0) * 3600:
                stopped.append(f"eval-{name} (not started)")
                print(f"===== eval-{name}: skipped, session nearly over", flush=True)
                continue
            sh(f"eval-{name}", f"{sys.executable} eval_pair.py --no-base --adapter {path} "
                               f"--out {WORK}/runs/{name} {base_root}",
               env={"CUDA_VISIBLE_DEVICES": str(gpu)}, required=False)

    def score_base_then_checkpoints():
        with open(LOGS / "eval-base.txt", "w") as base_log:
            code = subprocess.Popen(
                until_limit(f"{sys.executable} eval_pair.py --base-only {base_root}"), shell=True,
                cwd=SRC, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                stdout=base_log, stderr=subprocess.STDOUT).wait()
        print(f"===== eval-base: exit {code} (log in logs/eval-base.txt)", flush=True)
        if code:
            (stopped if code == 124 else failures).append("eval-base")
            return
        score_checkpoints(0)

    gpu0 = threading.Thread(target=score_base_then_checkpoints)
    gpu0.start()
    score_checkpoints(1)
    gpu0.join()
    if "eval-base" in failures + stopped:
        finish()
    for name, path in checkpoints:
        if not (WORK / "runs" / name / "results.json").exists():
            print(f"===== compare-{name}: not scored to the end yet, nothing to compare",
                  flush=True)
            continue
        sh(f"compare-{name}", f"{sys.executable} eval_pair.py --reuse --adapter {path} "
                              f"--out {WORK}/runs/{name} {base_root}",
           env={"CUDA_VISIBLE_DEVICES": "0"}, required=False)
elif MODE == "val":
    paths = ",".join(str(path) for _, path in find_checkpoints())
    sh("val", f"{sys.executable} train_coldcap.py --out {WORK}/outputs/val "
              f"--validate-only {paths} {EXTRA}")
else:
    failures.append(f"unknown MODE {MODE}")

# Rollout sync copies are scratch; keep the output small.
sh("cleanup", f"rm -rf {out}/sync", required=False)
finish()
