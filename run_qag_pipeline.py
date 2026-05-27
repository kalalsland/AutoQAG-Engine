#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QAG end-to-end pipeline: generate questions then review them."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

QAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = QAG_DIR.parent
GENERATE_SCRIPT = QAG_DIR / "generate_questions.py"
REVIEW_SCRIPT = QAG_DIR / "review_questions.py"
DEFAULT_EXTERN_DIR = QAG_DIR / "extern_data"
DEFAULT_OUTPUT_DIR = QAG_DIR / "output"
DEFAULT_REPORT_DIR = QAG_DIR / "output" / "reports"


def run_step(name: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n[QAG-PIPELINE] {name}")
    print("[QAG-PIPELINE] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Full QAG pipeline: generate questions, then run all review steps."
    )
    parser.add_argument("--source", choices=["internal", "external", "mixed"], default="mixed",
                        help="data source: internal, external, or mixed")
    parser.add_argument("--paper-range", default="2-3",
                        help="papers per question, e.g. 1, 2, 2-3, auto")
    parser.add_argument("--hops", default="1,2,3",
                        help="hop lengths, e.g. 1, 2, 3, 4, 1,2,3")
    parser.add_argument("--domains", default="FABS,HCFG,MECH,POPT",
                        help="comma-separated domain codes")
    parser.add_argument("--num-per-domain", type=int, default=2,
                        help="questions per domain per hop")
    parser.add_argument("--extern-dir", default=str(DEFAULT_EXTERN_DIR),
                        help="expert PDF directory, default QAG/extern_data")
    parser.add_argument("--kb-db", default=None,
                        help="internal kb.db path; default: auto-search")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="question output directory, default QAG/output")
    parser.add_argument("--start-index", type=int, default=0,
                        help="starting question index; 0 = auto-increment from existing")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR),
                        help="review report output directory, default QAG/output/reports")
    parser.add_argument("--dry-run", action="store_true",
                        help="print generation plan without calling the LLM")
    parser.add_argument("--skip-review", action="store_true",
                        help="generate only, skip review step")
    parser.add_argument("--no-kb-check", action="store_true",
                        help="skip KB reference validation in review")
    parser.add_argument("--with-llm-judge", action="store_true",
                        help="run LLM-as-a-Judge automated scoring in review")
    parser.add_argument("--model", default="gpt-4o",
                        help="LLM judge model name, default gpt-4o")
    parser.add_argument("--limit", type=int, default=0,
                        help="limit LLM judge to first N questions; 0 = all")
    args = parser.parse_args()

    generate_cmd = [
        sys.executable,
        str(GENERATE_SCRIPT),
        "--source", args.source,
        "--paper-range", args.paper_range,
        "--hops", args.hops,
        "--domains", args.domains,
        "--num-per-domain", str(args.num_per_domain),
        "--extern-dir", args.extern_dir,
        "--output-dir", args.output_dir,
        "--start-index", str(args.start_index),
    ]
    if args.kb_db:
        generate_cmd += ["--kb-db", args.kb_db]
    if args.dry_run:
        generate_cmd.append("--dry-run")

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    run_step("Generation", generate_cmd, env)

    if args.skip_review:
        print("\n[QAG-PIPELINE] skipping review")
        return

    review_cmd = [
        sys.executable,
        str(REVIEW_SCRIPT),
        "--input-dir", args.output_dir,
        "--report-dir", args.report_dir,
    ]
    if args.no_kb_check:
        review_cmd.append("--no-kb-check")
    if args.with_llm_judge:
        review_cmd += ["--with-llm-judge", "--model", args.model]
        if args.limit:
            review_cmd += ["--limit", str(args.limit)]

    run_step("Review", review_cmd, env)
    print(f"\n[QAG-PIPELINE] done. questions: {args.output_dir}")
    print(f"[QAG-PIPELINE] reports: {args.report_dir}")


if __name__ == "__main__":
    main()
