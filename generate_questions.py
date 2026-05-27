#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QAG question generation entry point.

Thin wrapper around pipline/auto_generate_v3.py.
Put your PDFs into QAG/extern_data, then run this script.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

QAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = QAG_DIR.parent
GENERATOR = QAG_DIR / "pipline" / "auto_generate_v3.py"
DEFAULT_EXTERN_DIR = QAG_DIR / "extern_data"
DEFAULT_OUTPUT_DIR = QAG_DIR / "output"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Generate benchmark questions from internal KB, external PDFs, or both."
    )
    parser.add_argument("--source", choices=["internal", "external", "mixed"], default="mixed",
                        help="data source: internal=KB only, external=PDF only, mixed=KB+PDF")
    parser.add_argument("--paper-range", default="2-3",
                        help="papers per question, e.g. 1, 2, 2-3, auto")
    parser.add_argument("--hops", default="1,2,3",
                        help="hop lengths, e.g. 1, 2, 3, 4, 1,2,3")
    parser.add_argument("--question-types", default="",
                        help="force question types independent of hops: factual,multi_hop,synthesis,creative or L1-L4")
    parser.add_argument("--domains", default="FABS,HCFG,MECH,POPT",
                        help="comma-separated domain codes")
    parser.add_argument("--num-per-domain", type=int, default=2,
                        help="questions per domain per hop")
    parser.add_argument("--extern-dir", default=str(DEFAULT_EXTERN_DIR),
                        help="expert PDF directory, default QAG/extern_data")
    parser.add_argument("--kb-db", default=None,
                        help="internal kb.db path; default: auto-search QAG/intern_data")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="question output directory, default QAG/output")
    parser.add_argument("--start-index", type=int, default=0,
                        help="starting question index; 0 = auto-increment from existing")
    parser.add_argument("--dry-run", action="store_true",
                        help="print paper selection plan without calling the LLM")
    args, passthrough = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(GENERATOR),
        "--source", args.source,
        "--paper-range", args.paper_range,
        "--hops", args.hops,
        "--question-types", args.question_types,
        "--domains", args.domains,
        "--num-per-domain", str(args.num_per_domain),
        "--extern-dir", args.extern_dir,
        "--output-dir", args.output_dir,
        "--start-index", str(args.start_index),
    ]
    if args.kb_db:
        cmd += ["--kb-db", args.kb_db]
    if args.dry_run:
        cmd.append("--dry-run")
    cmd += passthrough

    print("[QAG-GENERATE] " + " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT), env=env)


if __name__ == "__main__":
    main()
