#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the QAG question evaluation pipeline.

Default local pipeline:
  1. structure self-check
  2. local quality checks
  3. explicit reasoning-path validation
  4. final review artifact export

LLM-as-a-Judge is optional because it calls the remote OpenAI-compatible API:
  python QAG/pipline/evaluation.py --with-llm-judge --model <model-name>
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

QAG_DIR = Path(__file__).resolve().parent.parent
SCRIPT_DIR = QAG_DIR / "script"
DEFAULT_INPUT_DIR = QAG_DIR / "output"
DEFAULT_REPORT_DIR = QAG_DIR / "output" / "reports"


def run_step(name: str, args: list[str]) -> None:
    print(f"\n[QAG-EVAL] {name}")
    print("[QAG-EVAL] " + " ".join(args))
    subprocess.run(args, check=True, cwd=str(QAG_DIR.parent))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="question directory, default QAG/output")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR), help="report output directory")
    parser.add_argument("--no-kb-check", action="store_true", help="skip KB reference validation in self-check")
    parser.add_argument("--with-llm-judge", action="store_true", help="run LLM-as-a-Judge review")
    parser.add_argument("--model", default="gpt-4o", help="LLM judge model name")
    parser.add_argument("--limit", type=int, default=0, help="limit LLM judge to first N questions; 0 = all")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable
    selfcheck_cmd = [
        python,
        str(SCRIPT_DIR / "selfcheck_questions.py"),
        "--input-dir",
        str(input_dir),
        "--output",
        str(report_dir / "selfcheck_report.md"),
    ]
    if args.no_kb_check:
        selfcheck_cmd.append("--no_kb_check")

    run_step("Structure self-check", selfcheck_cmd)
    run_step("Local quality checks", [
        python,
        str(SCRIPT_DIR / "check_question_quality.py"),
        "--input-dir",
        str(input_dir),
        "--out",
        str(report_dir / "quality_check_report.md"),
        "--json_out",
        str(report_dir / "question_quality_metrics.json"),
    ])
    run_step("Reasoning-path validation", [
        python,
        str(SCRIPT_DIR / "validate_reasoning_paths.py"),
        "--input-dir",
        str(input_dir),
        "--out",
        str(report_dir / "reasoning_path_validation.md"),
        "--json-out",
        str(report_dir / "reasoning_path_validation.json"),
    ])

    if args.with_llm_judge:
        llm_cmd = [
            python,
            str(SCRIPT_DIR / "llm_judge_questions.py"),
            "--input-dir",
            str(input_dir),
            "--model",
            args.model,
            "--out",
            str(report_dir / "llm_judge_report.md"),
            "--json-out",
            str(report_dir / "llm_judge_question_scores.json"),
        ]
        if args.limit:
            llm_cmd += ["--limit", str(args.limit)]
        run_step("LLM-as-a-Judge review", llm_cmd)
    else:
        print("\n[QAG-EVAL] skip LLM judge: add --with-llm-judge to run")

    run_step("Export final review artifacts", [
        python,
        str(SCRIPT_DIR / "export_final_questions.py"),
        "--input-dir",
        str(input_dir),
        "--out-json",
        str(report_dir / "final_questions.json"),
        "--out-md",
        str(report_dir / "final_questions_for_review.md"),
    ])
    print(f"\n[QAG-EVAL] done. reports: {report_dir}")


if __name__ == "__main__":
    main()
