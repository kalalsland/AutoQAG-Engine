#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QAG generated-question structure self-check.

This script is the lightweight first-pass checker for QAG/output. It checks
whether each generated JSON is structurally complete, evaluable, and consistent
with the declared difficulty/hop settings. It does not modify questions.

Usage:
  python QAG/script/selfcheck_questions.py
  python QAG/script/selfcheck_questions.py --input-dir QAG/output
  python QAG/script/selfcheck_questions.py --no_kb_check
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

QAG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = QAG_DIR.parent
DEFAULT_INPUT_DIR = QAG_DIR / "output"
REPORT_DIR = QAG_DIR / "output" / "reports"
DEFAULT_REPORT = REPORT_DIR / "selfcheck_report.md"
DEFAULT_USABLE_IDS = REPORT_DIR / "usable_question_ids.json"

LKE_CANDIDATES = [
    REPO_ROOT / "literature_knowledge_extractor_new(1)" / "literature_knowledge_extractor_new",
    REPO_ROOT / "literature_knowledge_extractor_new",
]
ENV_LKE_ROOT = os.environ.get("LKE_ROOT")
LKE_ROOT = Path(ENV_LKE_ROOT).expanduser().resolve() if ENV_LKE_ROOT else next(
    (p for p in LKE_CANDIDATES if p.exists()),
    LKE_CANDIDATES[0],
)
KB_DB_PATH = LKE_ROOT / "kb_mvp" / "data" / "kb.db"

SKIP_JSON_NAMES = {
    "generation_manifest.json",
    "question_quality_metrics.json",
    "reasoning_path_validation.json",
    "llm_judge_question_scores.json",
    "usable_question_ids.json",
    "final_questions.json",
    "final_40_questions.json",
}

REQUIRED_TOP_KEYS = [
    "id",
    "question",
    "difficulty_level",
    "hop_count",
    "recommended_papers",
    "gold_evidence",
    "expected_path_nodes",
    "ground_truth",
]
REQUIRED_GT_KEYS = ["answer", "key_points"]
PLACEHOLDER_RE = re.compile(r"(TBD|TODO|FIXME|placeholder|fill[_ -]?me)", re.I)
LEVEL_HOP_RANGE = {
    "L1": (1, 2),
    "L2": (2, 3),
    "L3": (3, 4),
    "L4": (4, 6),
}


class KBVerifier:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.available = db_path.exists()
        self.titles: set[str] = set()
        if self.available:
            self._load_titles()

    def _load_titles(self) -> None:
        try:
            conn = sqlite3.connect(str(self.db_path))
            rows = conn.execute("SELECT title FROM papers_metadata WHERE title IS NOT NULL").fetchall()
            conn.close()
            self.titles = {normalize_title(r[0]) for r in rows if r and r[0]}
        except Exception:
            self.available = False
            self.titles = set()

    def title_exists(self, title: str) -> bool | None:
        if not self.available:
            return None
        return normalize_title(title) in self.titles


def normalize_title(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or bool(PLACEHOLDER_RE.search(value))
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0 or all(is_blank(v) for v in value)
    if isinstance(value, dict):
        return len(value) == 0 or all(is_blank(v) for v in value.values())
    return False


def load_questions(input_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not input_dir.exists():
        return []
    items: list[tuple[Path, dict[str, Any]]] = []
    for fp in sorted(input_dir.rglob("*.json")):
        if fp.name in SKIP_JSON_NAMES:
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "id" in data and "question" in data:
            items.append((fp, data))
    return items


def paper_title(paper: Any) -> str:
    if isinstance(paper, str):
        return paper
    if isinstance(paper, dict):
        return paper.get("title") or paper.get("paper_title") or paper.get("name") or ""
    return str(paper or "")


def check_question(fp: Path, q: dict[str, Any], kb: KBVerifier) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    for key in REQUIRED_TOP_KEYS:
        if key not in q:
            issues.append(f"missing field: {key}")
        elif is_blank(q.get(key)):
            issues.append(f"empty or placeholder: {key}")

    gt = q.get("ground_truth") or {}
    if not isinstance(gt, dict):
        issues.append("ground_truth is not an object")
        gt = {}
    for key in REQUIRED_GT_KEYS:
        if is_blank(gt.get(key)):
            issues.append(f"ground_truth.{key} is empty or placeholder")

    level = str(q.get("difficulty_level") or "").upper()
    hop = q.get("hop_count")
    try:
        hop_int = int(hop)
    except Exception:
        hop_int = 0
        issues.append("hop_count is not an integer")
    if level in LEVEL_HOP_RANGE and hop_int:
        low, high = LEVEL_HOP_RANGE[level]
        if not (low <= hop_int <= high):
            issues.append(f"{level} hop_count={hop_int} outside recommended range {low}-{high}")

    path_nodes = q.get("expected_path_nodes") or []
    if isinstance(path_nodes, list) and hop_int:
        if len(path_nodes) < hop_int + 1:
            issues.append(f"expected_path_nodes count {len(path_nodes)} < hop_count+1={hop_int + 1}")
    else:
        issues.append("expected_path_nodes is not a list")

    evidence = q.get("gold_evidence") or []
    if not isinstance(evidence, list):
        issues.append("gold_evidence is not a list")
    elif hop_int and len(evidence) < min(hop_int, 2):
        warnings.append(f"gold_evidence count {len(evidence)} is low")

    refs = q.get("recommended_papers") or []
    ref_results = []
    if isinstance(refs, list):
        for p in refs:
            title = paper_title(p)
            if not title:
                issues.append("recommended_papers contains an empty title")
                continue
            hit = kb.title_exists(title)
            ref_results.append({"title": title, "kb_hit": hit})
            if hit is False:
                warnings.append(f"reference not found in KB: {title[:80]}")
    else:
        issues.append("recommended_papers is not a list")

    status = "ok"
    if issues:
        status = "blank" if any("empty or placeholder" in x or "missing field" in x for x in issues) else "partial"
    elif warnings:
        status = "partial"

    return {
        "id": q.get("id", fp.stem),
        "file": str(fp),
        "level": level,
        "hop_count": hop_int,
        "source_mode": (q.get("annotation_meta") or {}).get("source_mode", ""),
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "reference_checks": ref_results,
    }


def build_report(results: list[dict[str, Any]], kb: KBVerifier, input_dir: Path) -> str:
    total = len(results)
    by_status = Counter(r["status"] for r in results)
    by_level = Counter(r["level"] for r in results)
    by_source = Counter(r["source_mode"] for r in results)
    ok = by_status.get("ok", 0)
    score = round(ok / total * 100, 2) if total else 0.0
    kb_display = KB_DB_PATH.relative_to(REPO_ROOT) if KB_DB_PATH.exists() else KB_DB_PATH

    lines = [
        "# QAG Structure Self-Check Report",
        "",
        f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Input dir: `{input_dir}`",
        f"- Total questions: {total}",
        f"- Structure pass rate: {score}%",
        f"- KB database: `{kb_display}` ({'available' if kb.available else 'unavailable or skipped'})",
        "",
        "## Distribution",
        "",
        "| Dimension | Distribution |",
        "| --- | --- |",
        "| Status | " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())) + " |",
        "| Difficulty | " + ", ".join(f"{k}={v}" for k, v in sorted(by_level.items())) + " |",
        "| Source mode | " + ", ".join(f"{k or 'unknown'}={v}" for k, v in sorted(by_source.items())) + " |",
        "",
        "## Issue List",
        "",
        "| ID | Status | Level | Hops | Issues/Warnings |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for r in results:
        notes = "; ".join((r["issues"] + r["warnings"])[:6]) or "-"
        lines.append(f"| {r['id']} | {r['status']} | {r['level']} | {r['hop_count']} | {notes} |")

    lines += [
        "",
        "## Legend",
        "",
        "- `ok`: all required fields, answer, key points, evidence, and path nodes are usable for evaluation.",
        "- `partial`: evaluable but has missing KB reference, low evidence count, or minor difficulty/hop mismatch.",
        "- `blank`: has missing fields, empty values, or placeholders — needs regeneration.",
        "",
        "*Script: `QAG/script/selfcheck_questions.py`*",
    ]
    return "\n".join(lines) + "\n"


def write_empty_report(input_dir: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "# QAG Structure Self-Check Report\n\n"
        f"- Input dir: `{input_dir}`\n"
        "- Total questions: 0\n\n"
        "No question JSON files found. Run the generation pipeline first.\n",
        encoding="utf-8",
    )
    DEFAULT_USABLE_IDS.write_text("[]\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="directory to check, default QAG/output")
    parser.add_argument("--no_kb_check", action="store_true", help="skip KB reference validation")
    parser.add_argument("--output", default=str(DEFAULT_REPORT))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    items = load_questions(input_dir)
    if not items:
        write_empty_report(input_dir, output_path)
        print(f"[WARN] no questions found under {input_dir}")
        print(f"[OK] report: {output_path}")
        return

    kb = KBVerifier(Path("/nonexistent")) if args.no_kb_check else KBVerifier(KB_DB_PATH)
    print(f"[INFO] loaded questions: {len(items)}")
    print(f"[INFO] kb: {'OK' if kb.available else 'unavailable'} {KB_DB_PATH}")

    results = [check_question(fp, q, kb) for fp, q in items]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_report(results, kb, input_dir), encoding="utf-8")

    usable = [r["id"] for r in results if r["status"] != "blank"]
    usable_path = output_path.parent / "usable_question_ids.json"
    usable_path.write_text(json.dumps(usable, indent=2, ensure_ascii=False), encoding="utf-8")

    by_status = Counter(r["status"] for r in results)
    print(f"[OK] report: {output_path}")
    print(f"[OK] usable ids: {usable_path}")
    print(f"[SUMMARY] ok={by_status.get('ok', 0)} partial={by_status.get('partial', 0)} blank={by_status.get('blank', 0)}")


if __name__ == "__main__":
    main()
