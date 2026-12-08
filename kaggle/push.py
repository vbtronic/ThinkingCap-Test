#!/usr/bin/env python3
# Copyright 2026 Viktor Brunclík
# SPDX-License-Identifier: Apache-2.0
"""Push kaggle/kernel.py as a private GPU T4 x2 script kernel and start it.

    python kaggle/push.py smoke                         # quick check of every part
    python kaggle/push.py train --extra "--steps 200"
    python kaggle/push.py bench                         # tokens/s per vLLM attention backend
    python kaggle/push.py train --budget-hours 6        # stop + checkpoint before quota ends
    python kaggle/push.py eval --checkpoint ckpt-00020,ckpt-00030 --source <user>/coldcap-train

Needs the Kaggle CLI and a token (~/.kaggle/access_token or KAGGLE_API_TOKEN).
The kernel clones the repo from GitHub at --commit (default: the local HEAD, which must be pushed).
Follow it with:  kaggle kernels status <id>   and   kaggle kernels output <id> -p <dir>
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("smoke", "train", "eval", "bench", "speed", "val"))
    parser.add_argument("--user", default="viktorbrunclk")
    parser.add_argument("--slug", help="Kernel name (default: coldcap-<mode>)")
    parser.add_argument("--commit", help="Git commit to run (default: local HEAD)")
    parser.add_argument("--extra", default="", help="Extra flags for the training/eval script")
    parser.add_argument("--resume-from", default="", help="Path under /kaggle/input to resume from")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--budget-hours", default="",
                        help="Weekly GPU quota left: the kernel stops and saves before it runs out")
    parser.add_argument("--source", action="append", default=[],
                        help="Kernel whose output to attach as input (user/slug), repeatable")
    parser.add_argument("--dataset", action="append", default=[],
                        help="Dataset to attach as input (user/slug), repeatable")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    # The image the author's working kernels ran on; an empty image left a kernel QUEUED for hours.
    parser.add_argument("--docker-image", default="gcr.io/kaggle-private-byod/python@sha256:"
                        "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
    parser.add_argument("--kaggle", default="kaggle", help="How to call the CLI")
    arguments = parser.parse_args()

    commit = arguments.commit or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                text=True, check=True).stdout.strip()
    slug = arguments.slug or f"coldcap-{arguments.mode}"
    script = (HERE / "kernel.py").read_text()
    for name, value in (("MODE", arguments.mode), ("COMMIT", commit), ("EXTRA", arguments.extra),
                        ("RESUME_FROM", arguments.resume_from), ("CHECKPOINT", arguments.checkpoint),
                        ("BUDGET_H", arguments.budget_hours)):
        script, count = re.subn(rf'^{name} = ".*?"', f"{name} = {json.dumps(value)}", script,
                                count=1, flags=re.MULTILINE)
        if count != 1:
            raise SystemExit(f"kernel.py has no {name} line")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / f"{slug}.py").write_text(script)
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{arguments.user}/{slug}", "title": slug, "code_file": f"{slug}.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": arguments.dataset, "competition_sources": [], "model_sources": [],
            "kernel_sources": arguments.source, "machine_shape": arguments.accelerator,
            "docker_image": arguments.docker_image,
        }, indent=2))
        command = arguments.kaggle.split() + ["kernels", "push", "-p", str(folder),
                                              "--accelerator", arguments.accelerator]
        print(f"pushing {arguments.user}/{slug} at {commit[:8]} ({arguments.mode})")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
