#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare question-set quality metrics and export an Excel-friendly CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

QAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = QAG_DIR.parent

CURRENT_DIR = QAG_DIR / "output"
BASELINE_DIR = REPO_ROOT / "bench" / "data" / "baseline_before_prompt_optimization"
EXPERT_DIR = QAG_DIR / "expert_reference"
DEFAULT_OUT = QAG_DIR / "question_set_comparison_metrics.csv"

NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*(?:GHz|MHz|kHz|Hz|dB|dBi|mm|cm|m|nm|um|μm|%|°|deg|rad)?", re.I)
# Domain-specific terms for this example domain (electromagnetic metamaterials).
# Replace or extend for your own domain when adapting this tool.
DOMAIN_TERMS = [
    "FSS", "FSR", "rasorber", "absorber", "metamaterial", "metasurface",
    "RCS", "FBW", "passband", "transmission", "absorption", "polarization",
    "frequency", "GHz", "PIN", "diode", "impedance", "resonance",
]
BAD_KP_PREFIX = re.compile(r"^(therefore|so|meanwhile|additionally|this|the|it|they|it|this|these)\b", re.I)


def section(text: str, heading: str) -> str:
    pattern = rf"(?ims)^##\s+{re.escape(heading)}\s*$([\s\S]*?)(?=^##\s+|\Z)"
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def subsection(text: str, heading: str) -> str:
    pattern = rf"(?ims)^###\s+{re.escape(heading)}\s*$([\s\S]*?)(?=^###\s+|^##\s+|\Z)"
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def bullet_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            out.append(line[2:].strip())
    return out


def meta_value(text: str, key: str) -> str:
    m = re.search(rf"(?im)^-\s*{re.escape(key)}\s*:\s*(.+?)\s*$", text)
    return m.group(1).strip() if m else ""


def load_json_questions(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not root.exists():
        return items
    for fp in sorted(root.rglob("*.json")):
        if "reports" in fp.parts or fp.name == "generation_manifest.json":
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("id") and data.get("question"):
            data["_file"] = str(fp)
            items.append(data)
    return items


def load_expert_md_questions(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not root.exists():
        return items
    for fp in sorted(root.rglob("*.md")):
        if fp.name.startswith("_"):
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        gt = section(text, "Ground Truth")
        answer = subsection(gt, "Answer") or gt
        evidence_section = section(text, "Gold Evidence")
        evidence = []
        for block in re.split(r"(?im)^###\s+Evidence\s+\d+\s*$", evidence_section):
            ev_text = ""
            ev_source = ""
            for line in block.splitlines():
                s = line.strip()
                if s.startswith("- text:"):
                    ev_text = s.split(":", 1)[1].strip()
                elif s.startswith("- source:"):
                    ev_source = s.split(":", 1)[1].strip()
            if ev_text or ev_source:
                evidence.append({"text": ev_text, "source": ev_source})
        items.append({
            "id": meta_value(text, "id") or fp.stem,
            "question": section(text, "Question"),
            "difficulty_level": meta_value(text, "difficulty_level"),
            "domain": (meta_value(text, "id") or fp.stem).split("-", 1)[0],
            "intent": meta_value(text, "intent"),
            "hop_count": int(meta_value(text, "hop_count") or 0),
            "recommended_papers": bullet_lines(section(text, "Recommended Papers")),
            "expected_path_nodes": bullet_lines(section(text, "Expected Path Nodes")),
            "gold_evidence": evidence,
            "ground_truth": {
                "answer": answer,
                "key_points": bullet_lines(section(gt, "Key Points")),
            },
            "annotation_meta": {"source_mode": meta_value(text, "source_mode") or "expert_md"},
            "_file": str(fp),
        })
    return items


def text_len(value: Any) -> int:
    return len(str(value or "").strip())


def evidence_items(q: dict[str, Any]) -> list[Any]:
    ev = q.get("gold_evidence") or []
    return ev if isinstance(ev, list) else []


def key_points(q: dict[str, Any]) -> list[str]:
    gt = q.get("ground_truth") or {}
    kps = gt.get("key_points") if isinstance(gt, dict) else []
    return [str(x) for x in kps] if isinstance(kps, list) else []


def answer_text(q: dict[str, Any]) -> str:
    gt = q.get("ground_truth") or {}
    return str(gt.get("answer") or "") if isinstance(gt, dict) else ""


def evidence_text_and_source(ev: Any) -> tuple[str, str]:
    if isinstance(ev, dict):
        return str(ev.get("text") or ""), str(ev.get("source") or "")
    return str(ev or ""), ""


def kp_quality(q: dict[str, Any]) -> float:
    kps = key_points(q)
    if not kps:
        return 0.0
    scores = []
    for kp in kps:
        s = kp.strip()
        ok = bool(s)
        ok = ok and len(s) <= 120
        ok = ok and not BAD_KP_PREFIX.search(s)
        scores.append(1.0 if ok else 0.5)
    return mean(scores)


def completeness(q: dict[str, Any]) -> float:
    checks = [
        bool(q.get("id")),
        bool(q.get("question")),
        bool(q.get("recommended_papers")),
        bool(q.get("expected_path_nodes")),
        bool(evidence_items(q)),
        bool(answer_text(q)),
        bool(key_points(q)),
        bool(q.get("difficulty_level")),
        bool(q.get("domain")),
        bool(q.get("hop_count")),
    ]
    return sum(1 for x in checks if x) / len(checks)


def source_traceability(q: dict[str, Any]) -> float:
    ev = evidence_items(q)
    if not ev:
        return 0.0
    vals = []
    for item in ev:
        text, source = evidence_text_and_source(item)
        vals.append(1.0 if text.strip() and source.strip() else 0.5 if text.strip() else 0.0)
    return mean(vals)


def numeric_grounding(q: dict[str, Any]) -> float:
    answer_nums = set(m.group(0).replace(" ", "").lower() for m in NUMBER_RE.finditer(answer_text(q)))
    if not answer_nums:
        return 1.0
    ev_text = " ".join(evidence_text_and_source(ev)[0] for ev in evidence_items(q))
    ev_nums = set(m.group(0).replace(" ", "").lower() for m in NUMBER_RE.finditer(ev_text))
    if not ev_nums:
        return 0.0
    core = lambda x: re.search(r"[-+]?\d+(?:\.\d+)?", x).group(0) if re.search(r"[-+]?\d+(?:\.\d+)?", x) else x
    ev_core = {core(x) for x in ev_nums}
    return len({n for n in answer_nums if core(n) in ev_core}) / len(answer_nums)


def domain_specificity(q: dict[str, Any]) -> float:
    text = " ".join([
        str(q.get("question") or ""),
        answer_text(q),
        " ".join(evidence_text_and_source(ev)[0] for ev in evidence_items(q)),
    ]).lower()
    hits = sum(1 for term in DOMAIN_TERMS if term.lower() in text)
    return min(hits / 8, 1.0)


def average(values: list[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def summarize(name: str, kind: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    levels = Counter(str(q.get("difficulty_level") or "unknown") for q in items)
    domains = Counter(str(q.get("domain") or "unknown") for q in items)
    hops = [float(q.get("hop_count") or 0) for q in items]
    composite_parts = []
    for q in items:
        ev_per_hop = min(len(evidence_items(q)) / max(float(q.get("hop_count") or 1), 1.0), 1.0)
        composite_parts.append(mean([
            completeness(q),
            source_traceability(q),
            kp_quality(q),
            numeric_grounding(q),
            domain_specificity(q),
            ev_per_hop,
        ]))
    return {
        "question_set": name,
        "set_type": kind,
        "question_count": len(items),
        "L1_count": levels.get("L1", 0),
        "L2_count": levels.get("L2", 0),
        "L3_count": levels.get("L3", 0),
        "L4_count": levels.get("L4", 0),
        "domain_count": len([k for k in domains if k != "unknown"]),
        "avg_hop_count": average(hops),
        "avg_question_chars": average([text_len(q.get("question")) for q in items]),
        "avg_answer_chars": average([text_len(answer_text(q)) for q in items]),
        "avg_recommended_papers": average([len(q.get("recommended_papers") or []) for q in items]),
        "avg_path_nodes": average([len(q.get("expected_path_nodes") or []) for q in items]),
        "avg_gold_evidence": average([len(evidence_items(q)) for q in items]),
        "avg_key_points": average([len(key_points(q)) for q in items]),
        "avg_completeness": average([completeness(q) for q in items]),
        "avg_source_traceability": average([source_traceability(q) for q in items]),
        "avg_numeric_grounding": average([numeric_grounding(q) for q in items]),
        "avg_key_point_quality": average([kp_quality(q) for q in items]),
        "avg_domain_specificity": average([domain_specificity(q) for q in items]),
        "avg_composite_score": average(composite_parts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=str(CURRENT_DIR))
    parser.add_argument("--baseline", default=str(BASELINE_DIR))
    parser.add_argument("--expert", default=str(EXPERT_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    rows = [
        summarize("current_qag_optimized", "ours_after_optimization", load_json_questions(Path(args.current))),
        summarize("baseline_before_prompt_optimization", "ours_before_optimization", load_json_questions(Path(args.baseline))),
        summarize("expert_dualpol_switchable_fsr", "expert_reference", load_expert_md_questions(Path(args.expert))),
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] CSV: {out}")
    for row in rows:
        print(f"[SUMMARY] {row['question_set']}: n={row['question_count']} composite={row['avg_composite_score']}")


if __name__ == "__main__":
    main()
