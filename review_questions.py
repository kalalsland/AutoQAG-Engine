#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QAG question review entry point.

Wrapper around pipline/evaluation.py. Runs all local checks and exports a
review artifact. Add --with-llm-judge to call an LLM for automated scoring.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

QAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = QAG_DIR.parent
EVALUATOR = QAG_DIR / "pipline" / "evaluation.py"
DEFAULT_INPUT_DIR = QAG_DIR / "output"
DEFAULT_REPORT_DIR = QAG_DIR / "output" / "reports"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Review generated questions: self-check, quality check, path validation, optional LLM judge."
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR),
                        help="question directory, default QAG/output")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR),
                        help="report output directory, default QAG/output/reports")
    parser.add_argument("--no-kb-check", action="store_true",
                        help="skip KB reference validation in self-check")
    parser.add_argument("--with-llm-judge", action="store_true",
                        help="run LLM-as-a-Judge automated scoring")
    parser.add_argument("--model", default="gpt-4o",
                        help="LLM judge model name, default gpt-4o")
    parser.add_argument("--limit", type=int, default=0,
                        help="limit LLM judge to first N questions; 0 = all")
    args, passthrough = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(EVALUATOR),
        "--input-dir", args.input_dir,
        "--report-dir", args.report_dir,
    ]
    if args.no_kb_check:
        cmd.append("--no-kb-check")
    if args.with_llm_judge:
        cmd += ["--with-llm-judge", "--model", args.model]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
    cmd += passthrough

    print("[QAG-REVIEW] " + " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)


if __name__ == "__main__":
    main()
