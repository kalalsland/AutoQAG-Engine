#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_question_quality.py - Local quality checks for the generated benchmark questions.

The script intentionally avoids remote LLM calls. It measures the parts that can
be checked reproducibly from local JSON, kb.db, and expert PDF files:
  - evidence grounding against KB/PDF source text
  - numeric anchoring and numeric hallucination risk
  - key point style compliance
  - question similarity / duplicate risk
  - distribution by level, domain, intent, source mode

Usage:
  python QAG/script/check_question_quality.py
  python QAG/script/check_question_quality.py --input-dir QAG/output
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

QAG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = QAG_DIR.parent
DEFAULT_INPUT_DIR = QAG_DIR / "output"
REPORT_DIR = QAG_DIR / "output" / "reports"
PDF_DIR = QAG_DIR / "extern_data"
DEFAULT_REPORT = REPORT_DIR / "quality_check_report.md"
DEFAULT_JSON = REPORT_DIR / "question_quality_metrics.json"
DEFAULT_KB_CANDIDATES = [
    QAG_DIR / "intern_data" / "kb.db",
    QAG_DIR / "intern_data" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new(1)" / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
]

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?:\s*[–\-~]\s*[-+]?\d+(?:\.\d+)?)?\s*"
    r"(?:GHz|MHz|kHz|Hz|dB|dBi|mm|cm|m|nm|μm|um|°C|K|%|λ|rad|deg|°)?",
    re.I,
)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")
# Key point "three-no" style violations: no pronoun prefix, no connector prefix
BAD_KP_PREFIX_RE = re.compile(r"^(they|it|this|these|therefore|however|meanwhile|thus)\b", re.I)
CONNECTOR_RE = re.compile(r"\b(however|therefore|meanwhile|thus|but|and|or)\b", re.I)


@dataclass
class SourceCorpus:
    kb_by_uid: dict[str, str]
    pdf_by_name: dict[str, str]
    pdf_by_stem: dict[str, str]


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(norm_text(text))


def token_recall(candidate: str, reference: str) -> float:
    ref = set(tokenize(reference))
    cand = set(tokenize(candidate))
    if not ref:
        return 1.0
    return len(ref & cand) / len(ref)


def similarity(a: str, b: str) -> float:
    a2, b2 = norm_text(a), norm_text(b)
    if not a2 or not b2:
        return 0.0
    seq = SequenceMatcher(None, a2, b2).ratio()
    tok = min(token_recall(a2, b2), token_recall(b2, a2))
    return round(max(seq, tok), 4)


def candidate_windows(text: str, max_windows: int = 240) -> list[str]:
    parts = [p.strip() for p in re.split(r"[\r\n]+|(?<=[.!?])\s+", text or "") if p.strip()]
    windows = []
    for part in parts:
        if len(part) <= 900:
            windows.append(part)
        else:
            for i in range(0, len(part), 700):
                windows.append(part[i:i + 900])
        if len(windows) >= max_windows:
            break
    return windows or ([text[:1200]] if text else [])


def best_evidence_match(evidence: str, source_text: str) -> float:
    ev = norm_text(evidence)
    src = norm_text(source_text)
    if not ev or not src:
        return 0.0
    if ev in src:
        return 1.0
    best = 0.0
    for win in candidate_windows(source_text):
        seq = SequenceMatcher(None, ev, norm_text(win)).ratio()
        tok = token_recall(win, evidence)
        best = max(best, seq, tok)
        if best >= 0.95:
            break
    return round(best, 4)


def numbers_in(text: str) -> list[str]:
    nums = []
    for m in NUMBER_RE.finditer(text or ""):
        s = re.sub(r"\s+", "", m.group(0))
        if s and any(ch.isdigit() for ch in s):
            nums.append(s.lower())
    return nums


def number_core(num: str) -> str:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", num)
    return m.group(0) if m else num


def load_questions(input_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    items = []
    if not input_dir.exists():
        return items
    for fp in sorted(input_dir.rglob("*.json")):
        if fp.name in {"generation_manifest.json", "question_quality_metrics.json", "usable_question_ids.json"}:
            continue
        try:
            with fp.open(encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "question" in data and "id" in data:
                items.append((fp, data))
        except Exception:
            continue
    return items


def load_kb_texts(uids: set[str]) -> dict[str, str]:
    out = {}
    kb_db_path = next((p for p in DEFAULT_KB_CANDIDATES if p.exists()), None)
    if not kb_db_path:
        return out
    conn = sqlite3.connect(str(kb_db_path))
    try:
        for uid in sorted(uids):
            rows = conn.execute(
                "SELECT field_type, content FROM paper_chunks WHERE paper_id=?",
                (uid,),
            ).fetchall()
            if rows:
                out[uid] = "\n".join(f"[{r[0]}] {r[1]}" for r in rows if r[1])
    finally:
        conn.close()
    return out


def load_pdf_texts() -> tuple[dict[str, str], dict[str, str]]:
    by_name, by_stem = {}, {}
    try:
        import fitz
    except Exception:
        return by_name, by_stem
    if not PDF_DIR.exists():
        return by_name, by_stem
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        try:
            data = pdf.read_bytes()
            if not data.startswith(b"%PDF"):
                continue
            doc = fitz.open(stream=data, filetype="pdf")
            text = "\n".join(doc[i].get_text() for i in range(min(12, len(doc))))
            doc.close()
            by_name[pdf.name.lower()] = text
            by_stem[pdf.stem.lower()] = text
        except Exception:
            continue
    return by_name, by_stem


def build_source_corpus(items: list[tuple[Path, dict[str, Any]]]) -> SourceCorpus:
    uids = set()
    for _, q in items:
        for uid in (q.get("annotation_meta") or {}).get("source_paper_uids", []):
            if re.fullmatch(r"[0-9a-f]{16,40}", str(uid).lower()):
                uids.add(str(uid))
    pdf_by_name, pdf_by_stem = load_pdf_texts()
    return SourceCorpus(load_kb_texts(uids), pdf_by_name, pdf_by_stem)


def source_text_for_question(q: dict[str, Any], corpus: SourceCorpus) -> str:
    meta = q.get("annotation_meta") or {}
    texts = []
    for uid in meta.get("source_paper_uids", []):
        key = str(uid).lower()
        if key in corpus.kb_by_uid:
            texts.append(corpus.kb_by_uid[key])
            continue
        if key in corpus.pdf_by_name:
            texts.append(corpus.pdf_by_name[key])
            continue
        stem = Path(str(uid)).stem.lower()
        if stem in corpus.pdf_by_stem:
            texts.append(corpus.pdf_by_stem[stem])
    return "\n".join(texts)


def evidence_scores(q: dict[str, Any], source_text: str) -> dict[str, Any]:
    evidences = q.get("gold_evidence") or []
    if not evidences:
        return {"evidence_grounding_score": 0.0, "matched": 0, "total": 0, "details": []}
    details = []
    for ev in evidences:
        ev_text = ev.get("text", "") if isinstance(ev, dict) else str(ev)
        score = best_evidence_match(ev_text, source_text) if source_text else 0.0
        details.append({"text": ev_text[:80], "score": score})
    matched = sum(1 for d in details if d["score"] >= 0.6)
    return {
        "evidence_grounding_score": round(matched / len(evidences), 4),
        "matched": matched,
        "total": len(evidences),
        "details": details,
    }


def numeric_scores(q: dict[str, Any], source_text: str) -> dict[str, Any]:
    gt = q.get("ground_truth") or {}
    evidence_text = "\n".join(
        ev.get("text", "") if isinstance(ev, dict) else str(ev)
        for ev in q.get("gold_evidence") or []
    )
    answer_nums = numbers_in(gt.get("answer", ""))
    question_nums = numbers_in(q.get("question", ""))
    check_space = norm_text(evidence_text + "\n" + source_text)
    unsupported = []
    for num in answer_nums:
        core = number_core(num)
        if core and core not in check_space:
            unsupported.append(num)
    anchored_nums = [n for n in set(answer_nums + question_nums) if number_core(n) in check_space]
    return {
        "answer_numeric_count": len(answer_nums),
        "question_numeric_count": len(question_nums),
        "anchored_numeric_count": len(anchored_nums),
        "numeric_hallucination_count": len(unsupported),
        "unsupported_numbers": unsupported[:20],
    }


def key_point_scores(q: dict[str, Any]) -> dict[str, Any]:
    kps = (q.get("ground_truth") or {}).get("key_points") or []
    violations = []
    for i, kp in enumerate(kps, start=1):
        s = str(kp).strip()
        if len(s) < 8:
            violations.append(f"KP{i}: too_short")
        if BAD_KP_PREFIX_RE.search(s):
            violations.append(f"KP{i}: pronoun_or_connector_prefix")
        if CONNECTOR_RE.search(s) and len(s) > 60:
            violations.append(f"KP{i}: likely_multi_clause")
        if not numbers_in(s) and not re.search(r"[A-Za-z]{3,}|[一-鿿]{3,}", s):
            violations.append(f"KP{i}: weak_content")
    ok = max(len(kps) - len(set(v.split(":")[0] for v in violations)), 0)
    return {
        "key_point_count": len(kps),
        "kp_quality_score": round(ok / len(kps), 4) if kps else 0.0,
        "kp_violations": violations,
    }


def analyze(items: list[tuple[Path, dict[str, Any]]], corpus: SourceCorpus) -> tuple[list[dict], dict]:
    if not items:
        return [], {
            "count": 0,
            "scored_count": 0,
            "expert_exempt_count": 0,
            "by_level": Counter(),
            "by_domain": Counter(),
            "by_intent": Counter(),
            "by_source_mode": Counter(),
            "evidence_grounding_avg": 0.0,
            "numeric_hallucination_total": 0,
            "kp_quality_avg": 0.0,
            "source_text_found": 0,
            "similarity_risks": [],
        }

    rows = []
    for fp, q in items:
        src = source_text_for_question(q, corpus)
        ev = evidence_scores(q, src)
        num = numeric_scores(q, src)
        kp = key_point_scores(q)
        meta = q.get("annotation_meta") or {}
        is_expert = meta.get("source_mode", "") == "expert_pdf_only"
        rows.append({
            "id": q.get("id", fp.stem),
            "level": q.get("difficulty_level", ""),
            "domain": q.get("domain", ""),
            "intent": q.get("intent", ""),
            "source_mode": meta.get("source_mode", ""),
            "is_expert_pdf_only": is_expert,
            "source_text_found": bool(src),
            **ev,
            **num,
            **kp,
        })

    pair_risks = []
    for i, (_, qi) in enumerate(items):
        for _, qj in items[i + 1:]:
            if qi.get("difficulty_level") != qj.get("difficulty_level"):
                continue
            sim = similarity(qi.get("question", ""), qj.get("question", ""))
            if sim >= 0.45:
                pair_risks.append((qi.get("id"), qj.get("id"), sim))

    scored_rows = [r for r in rows if not r["is_expert_pdf_only"]]
    score_base = scored_rows or rows
    summary = {
        "count": len(rows),
        "scored_count": len(scored_rows),
        "expert_exempt_count": sum(1 for r in rows if r["is_expert_pdf_only"]),
        "by_level": Counter(r["level"] for r in rows),
        "by_domain": Counter(r["domain"] for r in rows),
        "by_intent": Counter(r["intent"] for r in rows),
        "by_source_mode": Counter(r["source_mode"] for r in rows),
        "evidence_grounding_avg": round(sum(r["evidence_grounding_score"] for r in score_base) / len(score_base), 4),
        "numeric_hallucination_total": sum(r["numeric_hallucination_count"] for r in score_base),
        "kp_quality_avg": round(sum(r["kp_quality_score"] for r in rows) / len(rows), 4),
        "source_text_found": sum(1 for r in rows if r["source_text_found"]),
        "similarity_risks": sorted(pair_risks, key=lambda x: x[2], reverse=True),
    }
    return rows, summary


def md_table(counter: Counter) -> list[str]:
    return [f"| {k or '(empty)'} | {v} |" for k, v in sorted(counter.items())]


def build_report(rows: list[dict], summary: dict) -> str:
    level_stats = defaultdict(list)
    source_stats = defaultdict(list)
    for r in rows:
        level_stats[r["level"]].append(r)
        source_stats[r["source_mode"]].append(r)

    lines = [
        "# Question Quality Check Report",
        "",
        "Generated by `QAG/script/check_question_quality.py` — local, reproducible, no LLM calls.",
        "Use this as a baseline quality layer before running LLM-as-a-Judge.",
        "",
        "## 1. Overview",
        "",
        f"- Total questions: {summary['count']}",
        f"- Questions scored for evidence/numeric grounding: {summary['scored_count']} (external-PDF-only excluded)",
        f"- External-PDF-only (expert) questions: {summary['expert_exempt_count']} (exempt from local KB grounding penalty)",
        f"- Questions with local source text found: {summary['source_text_found']} / {summary['count']}",
        f"- Average evidence grounding score (threshold 0.60): {summary['evidence_grounding_avg']}",
        f"- Total unsupported numeric values in answers: {summary['numeric_hallucination_total']}",
        f"- Average key-point quality score: {summary['kp_quality_avg']}",
        "",
        "## 2. Distribution",
        "",
        "### 2.1 Difficulty",
        "",
        "| Difficulty | Count |",
        "| --- | ---: |",
        *md_table(summary["by_level"]),
        "",
        "### 2.2 Domain",
        "",
        "| Domain | Count |",
        "| --- | ---: |",
        *md_table(summary["by_domain"]),
        "",
        "### 2.3 Intent",
        "",
        "| Intent | Count |",
        "| --- | ---: |",
        *md_table(summary["by_intent"]),
        "",
        "### 2.4 Source Mode",
        "",
        "| Source Mode | Count |",
        "| --- | ---: |",
        *md_table(summary["by_source_mode"]),
        "",
        "## 3. Local Check Results by Difficulty",
        "",
        "| Level | Count | Scored | Avg Evidence Grounding | Numeric Risks | Avg KP Score |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for level in sorted(level_stats):
        group = level_stats[level]
        scored_group = [r for r in group if not r["is_expert_pdf_only"]]
        metric_group = scored_group or group
        ev_avg = sum(r["evidence_grounding_score"] for r in metric_group) / len(metric_group)
        kp_avg = sum(r["kp_quality_score"] for r in group) / len(group)
        num_total = sum(r["numeric_hallucination_count"] for r in scored_group)
        scored_note = "yes" if scored_group else "exempt (expert)"
        lines.append(f"| {level} | {len(group)} | {scored_note} | {ev_avg:.4f} | {num_total} | {kp_avg:.4f} |")

    lines += [
        "",
        "## 4. Auto-generated vs Expert Questions",
        "",
        "Questions with `source_mode=external_pdf_only` are treated as expert-authored; "
        "their numeric values may come from out-of-KB papers or expert derivation and are exempt from local KB grounding penalty.",
        "",
        "| Group | Count | Scoring | Avg Evidence Grounding | Numeric Risks | Avg KP Score |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    auto = [r for r in rows if r["source_mode"] != "expert_pdf_only"]
    expert = [r for r in rows if r["source_mode"] == "expert_pdf_only"]
    for name, group in [("Auto-generated (L1-L3)", auto), ("Expert (L4)", expert)]:
        if not group:
            continue
        scored_group = [r for r in group if not r["is_expert_pdf_only"]]
        metric_group = scored_group or group
        ev_avg = sum(r["evidence_grounding_score"] for r in metric_group) / len(metric_group)
        kp_avg = sum(r["kp_quality_score"] for r in group) / len(group)
        num_total = sum(r["numeric_hallucination_count"] for r in scored_group)
        scoring_note = "local KB grounding scored" if scored_group else "exempt — expert review required"
        lines.append(f"| {name} | {len(group)} | {scoring_note} | {ev_avg:.4f} | {num_total} | {kp_avg:.4f} |")

    lines += [
        "",
        "## 5. High-risk Questions",
        "",
        "| ID | Risk | Detail |",
        "| --- | --- | --- |",
    ]
    risk_count = 0
    for r in rows:
        risks = []
        if (not r["is_expert_pdf_only"]) and r["source_text_found"] and r["evidence_grounding_score"] < 0.6:
            risks.append(("low evidence grounding", f"{r['matched']}/{r['total']} evidence items above threshold"))
        if (not r["is_expert_pdf_only"]) and r["numeric_hallucination_count"] > 0:
            risks.append(("unsupported numerics", ", ".join(r["unsupported_numbers"][:6])))
        if r["kp_quality_score"] < 0.75:
            risks.append(("key points need review", "; ".join(r["kp_violations"][:4])))
        for kind, desc in risks:
            risk_count += 1
            lines.append(f"| {r['id']} | {kind} | {desc} |")
    if risk_count == 0:
        lines.append("| - | none | all questions passed local thresholds |")

    lines += [
        "",
        "## 6. Similarity Risk",
        "",
        "| ID A | ID B | Similarity |",
        "| --- | --- | ---: |",
    ]
    for a, b, sim in summary["similarity_risks"][:20]:
        lines.append(f"| {a} | {b} | {sim:.4f} |")
    if not summary["similarity_risks"]:
        lines.append("| - | - | no same-level pairs above 0.45 |")

    lines += [
        "",
        "## 7. Summary",
        "",
        "- Structure checks are covered by `selfcheck_questions.py`; this script adds evidence, numeric, KP, and diversity checks.",
        "- For final release, prioritize fixing low evidence grounding and unsupported numerics in auto-generated questions.",
        "- Expert PDF-only questions are exempt from local KB grounding; they require manual expert review.",
        "- LLM-as-a-Judge can add semantic metrics (relevance, answerability, reasoning depth, anti-routine).",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="question directory, default QAG/output")
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    parser.add_argument("--json_out", default=str(DEFAULT_JSON))
    args = parser.parse_args()

    items = load_questions(Path(args.input_dir))
    corpus = build_source_corpus(items)
    rows, summary = analyze(items, corpus)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(rows, summary), encoding="utf-8")

    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps({"summary": summary, "questions": rows}, ensure_ascii=False, indent=2, default=dict),
        encoding="utf-8",
    )
    print(f"[OK] report: {out}")
    print(f"[OK] metrics: {json_out}")
    print(
        f"[SUMMARY] n={summary['count']} evidence_avg={summary['evidence_grounding_avg']} "
        f"numeric_risk={summary['numeric_hallucination_total']} kp_avg={summary['kp_quality_avg']}"
    )


if __name__ == "__main__":
    main()
