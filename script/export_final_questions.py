#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export generated questions into review-friendly artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

QAG_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = QAG_DIR / "output"
REPORT_DIR = QAG_DIR / "output" / "reports"
OUT_JSON = REPORT_DIR / "final_questions.json"
OUT_MD = REPORT_DIR / "final_questions_for_review.md"


def load_questions(input_dir: Path = DEFAULT_INPUT_DIR) -> list[dict]:
    items = []
    if not input_dir.exists():
        return items
    for fp in sorted(input_dir.rglob("*.json")):
        if fp.name == "generation_manifest.json":
            continue
        with fp.open(encoding="utf-8") as f:
            q = json.load(f)
        if isinstance(q, dict) and "id" in q and "question" in q:
            q["_file"] = str(fp)
            items.append(q)
    return items


def build_md(items: list[dict]) -> str:
    by_level = Counter(q.get("difficulty_level") for q in items)
    by_domain = Counter(q.get("domain") for q in items)
    by_intent = Counter(q.get("intent") for q in items)
    lines = [
        "# Generated Question Review",
        "",
        "Auto-aggregated from `QAG/output/` by `QAG/script/export_final_questions.py`.",
        "",
        "## Distribution Overview",
        "",
        f"- Total questions: {len(items)}",
        "- Difficulty: " + "; ".join(f"{k}={v}" for k, v in sorted(by_level.items())),
        "- Domain: " + "; ".join(f"{k}={v}" for k, v in sorted(by_domain.items())),
        "- Intent: " + "; ".join(f"{k}={v}" for k, v in sorted(by_intent.items())),
        "",
        "## Questions",
        "",
    ]
    for q in items:
        gt = q.get("ground_truth") or {}
        meta = q.get("annotation_meta") or {}
        lines += [
            f"### {q.get('id')}",
            "",
            f"- Difficulty: {q.get('difficulty_level')} / {q.get('difficulty_name')}",
            f"- Domain: {q.get('domain')} / {q.get('domain_name')}",
            f"- Intent: {q.get('intent')}",
            f"- Hops: {q.get('hop_count')}",
            f"- Source mode: {meta.get('source_mode', '')}",
            f"- File: `{q.get('_file')}`",
            "",
            "**Question**",
            "",
            q.get("question", ""),
            "",
            "**Recommended Papers**",
            "",
        ]
        for p in q.get("recommended_papers") or []:
            lines.append(f"- {p}")
        lines += [
            "",
            "**Answer**",
            "",
            gt.get("answer", ""),
            "",
            "**Key Points**",
            "",
        ]
        for kp in gt.get("key_points") or []:
            lines.append(f"- {kp}")
        lines += [
            "",
            "**Gold Evidence**",
            "",
        ]
        for ev in q.get("gold_evidence") or []:
            text = ev.get("text", "") if isinstance(ev, dict) else str(ev)
            source = ev.get("source", "") if isinstance(ev, dict) else ""
            lines.append(f"- Source: {source}  \n  Text: {text}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--out-json", default=str(OUT_JSON))
    parser.add_argument("--out-md", default=str(OUT_MD))
    args = parser.parse_args()

    items = load_questions(Path(args.input_dir))
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(build_md(items), encoding="utf-8")
    print(f"[OK] {out_json} ({len(items)} questions)")
    print(f"[OK] {out_md}")


if __name__ == "__main__":
    main()
