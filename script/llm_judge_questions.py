#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llm_judge_questions.py - LLM-as-a-Judge automated scoring.

Uses an OpenAI-compatible API to score each question across 7 dimensions.
Configure the endpoint via environment variables:
  QAG_LLM_BASE_URL  — API base URL (required; no default for security)
  QAG_API_KEY       — API key (fallback: OPENAI_API_KEY, then "EMPTY")
  QAG_JUDGE_MODEL   — model name (default: gpt-4o)

Usage:
  python QAG/script/llm_judge_questions.py
  python QAG/script/llm_judge_questions.py --input-dir QAG/output --model gpt-4o
  python QAG/script/llm_judge_questions.py --limit 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

QAG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = QAG_DIR.parent
DEFAULT_INPUT_DIR = QAG_DIR / "output"
DEFAULT_PDF_DIR = QAG_DIR / "extern_data"
REPORT_DIR = QAG_DIR / "output" / "reports"
DEFAULT_REPORT = REPORT_DIR / "llm_judge_report.md"
DEFAULT_JSON = REPORT_DIR / "llm_judge_question_scores.json"
# No default URL — must be set via QAG_LLM_BASE_URL env var
DEFAULT_BASE_URL = os.environ.get("QAG_LLM_BASE_URL", "")
DEFAULT_API_KEY = os.environ.get("QAG_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
DEFAULT_MODEL = os.environ.get("QAG_JUDGE_MODEL", "gpt-4o")
DEFAULT_KB_CANDIDATES = [
    QAG_DIR / "intern_data" / "kb.db",
    QAG_DIR / "intern_data" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new(1)" / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
]

JUDGE_SYSTEM = """You are an expert benchmark question reviewer for the scientific domain covered by the question set.
Your task is to evaluate question quality — not to answer the questions.
Score strictly, explainably, and reproducibly.
Distinguish carefully between:
1. internal_kb / mixed questions: evidence and numeric values must be supported by the provided source material or a clear derivation;
2. external_pdf_only (expert) questions: they do not require internal-KB coverage, but still need traceable out-of-KB PDF evidence or a justified expert derivation chain.
"""

JUDGE_PROMPT = """Please review the following KGQA question. Score each dimension 1-5 and return strict JSON.

[Scoring Dimensions]
1. relevance: Is the question tightly focused on the core content of the source material?
2. answerability: Can the question be answered from the given material/evidence/derivation?
3. reasoning_depth: Does the reasoning depth match hop_count and question_type?
4. evidence_traceability: Are gold_evidence and the answer traceable? external_pdf_only questions may use expert derivation, but must explain it.
5. anti_routine: Does the question require domain-specific knowledge, avoiding trivial general-knowledge questions?
6. numeric_grounding: Are numeric values in the answer supported by evidence or derived with a clear formula?
7. key_point_quality: Are key_points clear, single-point, standalone phrases without vague pronouns or connectors?

[Scoring Rules]
- Each dimension must be an integer or decimal between 1 and 5.
- overall is the mean of the 7 dimensions, rounded to 2 decimal places.
- Add risk flags when serious issues are found: LOW_RELEVANCE, UNANSWERABLE, SHALLOW_HOP, EVIDENCE_RISK, NUMERIC_RISK, KP_RISK, DUPLICATE_RISK, SOURCE_MISMATCH.
- comments: brief explanation in English.
- suggestions: 1-5 actionable improvement suggestions.

[Question JSON]
{question_json}

[Source Material Excerpt]
{source_excerpt}

Return only JSON in this exact shape:
{{
  "id": "...",
  "scores": {{
    "relevance": 0,
    "answerability": 0,
    "reasoning_depth": 0,
    "evidence_traceability": 0,
    "anti_routine": 0,
    "numeric_grounding": 0,
    "key_point_quality": 0
  }},
  "overall": 0,
  "pass": true,
  "flags": [],
  "comments": "...",
  "suggestions": []
}}"""


def resolve_kb_path(arg_path: str | None) -> Path | None:
    if arg_path:
        return Path(arg_path)
    return next((p for p in DEFAULT_KB_CANDIDATES if p.exists()), None)


def load_questions(input_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not input_dir.exists():
        return []
    items = []
    for fp in sorted(input_dir.rglob("*.json")):
        if fp.name in {"generation_manifest.json", "question_quality_metrics.json", "usable_question_ids.json"}:
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("id") and data.get("question"):
            items.append((fp, data))
    return items


def load_kb_texts(kb_path: Path | None, uids: set[str]) -> dict[str, str]:
    if not kb_path or not kb_path.exists() or not uids:
        return {}
    conn = sqlite3.connect(str(kb_path))
    try:
        out = {}
        for uid in sorted(uids):
            rows = conn.execute(
                "SELECT field_type, content FROM paper_chunks WHERE paper_id=?",
                (uid,),
            ).fetchall()
            if rows:
                out[uid.lower()] = "\n".join(f"[{r[0]}] {r[1]}" for r in rows if r[1])
        return out
    finally:
        conn.close()


def load_pdf_texts(pdf_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    by_name: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    try:
        import fitz
    except Exception:
        return by_name, by_stem
    if not pdf_dir.exists():
        return by_name, by_stem
    for pdf in sorted(pdf_dir.glob("*.pdf")):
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


def source_excerpt_for_question(
    q: dict[str, Any],
    kb_texts: dict[str, str],
    pdf_by_name: dict[str, str],
    pdf_by_stem: dict[str, str],
    max_chars_per_source: int = 1800,
) -> str:
    meta = q.get("annotation_meta") or {}
    parts = []
    for uid in meta.get("source_paper_uids", []):
        key = str(uid).lower()
        source_kind = ""
        text = ""
        if key in kb_texts:
            source_kind = "internal_kb"
            text = kb_texts[key]
        elif key in pdf_by_name:
            source_kind = "external_pdf"
            text = pdf_by_name[key]
        else:
            stem = Path(str(uid)).stem.lower()
            if stem in pdf_by_stem:
                source_kind = "external_pdf"
                text = pdf_by_stem[stem]
        if text:
            parts.append(f"[{source_kind} | {uid}]\n{text[:max_chars_per_source]}")
    return "\n\n--- source separator ---\n\n".join(parts)[:9000]


def build_client(api_key: str, base_url: str, timeout: float):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def strip_to_json(raw: str) -> str:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    m = re.search(r"\{[\s\S]*\}", raw)
    return m.group(0) if m else raw


def safe_json_loads(raw: str) -> dict[str, Any]:
    text = strip_to_json(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        out, in_str, esc = [], False, False
        for ch in text:
            if esc:
                out.append(ch); esc = False; continue
            if ch == "\\":
                out.append(ch); esc = True; continue
            if ch == '"':
                in_str = not in_str; out.append(ch); continue
            if in_str and ch in "\r\n\t":
                out.append(" ")
            else:
                out.append(ch)
        return json.loads("".join(out))


def call_judge(client, model: str, q: dict[str, Any], source_excerpt: str, retries: int = 2) -> dict[str, Any]:
    no_source_msg = "No local source material found; evaluate based on the evidence/source_mode in the question JSON."
    compact_question = json.dumps(q, ensure_ascii=False, indent=2)
    prompt = JUDGE_PROMPT.format(
        question_json=compact_question[:12000],
        source_excerpt=source_excerpt or no_source_msg,
    )
    last_error = ""
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=1800,
            )
            raw = resp.choices[0].message.content or ""
            result = safe_json_loads(raw)
            result.setdefault("id", q.get("id", ""))
            result.setdefault("flags", [])
            result.setdefault("suggestions", [])
            return result
        except Exception as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return {
        "id": q.get("id", ""),
        "scores": {},
        "overall": 0,
        "pass": False,
        "flags": ["JUDGE_CALL_FAILED"],
        "comments": last_error,
        "suggestions": ["Re-run the judge or check API/base_url/model availability."],
    }


def average_score(scores: dict[str, Any]) -> float:
    values = []
    for value in scores.values():
        try:
            values.append(float(value))
        except Exception:
            pass
    return round(sum(values) / len(values), 4) if values else 0.0


def build_report(results: list[dict[str, Any]], input_dir: Path, model: str) -> str:
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flag_counts: dict[str, int] = defaultdict(int)
    for r in results:
        by_level[r.get("level", "")].append(r)
        for flag in r.get("flags", []):
            flag_counts[flag] += 1

    avg_overall = sum(float(r.get("overall") or 0) for r in results) / len(results) if results else 0.0
    lines = [
        "# LLM-as-a-Judge Review Report",
        "",
        f"- Input dir: `{input_dir}`",
        f"- Judge model: `{model}`",
        f"- Total questions: {len(results)}",
        f"- Average overall score: {avg_overall:.4f}",
        "",
        "## 1. By Difficulty",
        "",
        "| Level | Count | Avg Overall | Passed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for level in sorted(by_level):
        group = by_level[level]
        avg = sum(float(r.get("overall") or 0) for r in group) / len(group)
        passed = sum(1 for r in group if r.get("pass"))
        lines.append(f"| {level or '(empty)'} | {len(group)} | {avg:.4f} | {passed} |")

    lines += [
        "",
        "## 2. Risk Flags",
        "",
        "| Flag | Count |",
        "| --- | ---: |",
    ]
    if flag_counts:
        for flag, count in sorted(flag_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"| {flag} | {count} |")
    else:
        lines.append("| none | 0 |")

    lines += [
        "",
        "## 3. Per-question Detail",
        "",
        "| ID | Level | Overall | Pass | Flags | Comments |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for r in results:
        flags = ", ".join(r.get("flags") or []) or "-"
        comments = str(r.get("comments", "")).replace("\n", " ")[:180]
        lines.append(
            f"| {r.get('id','')} | {r.get('level','')} | {float(r.get('overall') or 0):.2f} | "
            f"{bool(r.get('pass'))} | {flags} | {comments} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--kb-db", default="")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible API base URL (set QAG_LLM_BASE_URL)")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--limit", type=int, default=0, help="review only first N questions; 0 = all")
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args()

    if not args.base_url:
        print("[ERROR] LLM base URL is not configured. Set QAG_LLM_BASE_URL or pass --base-url.")
        raise SystemExit(1)

    input_dir = Path(args.input_dir)
    items = load_questions(input_dir)
    if args.limit:
        items = items[: args.limit]

    if not items:
        results: list[dict[str, Any]] = []
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_report(results, input_dir, args.model), encoding="utf-8")
        json_out = Path(args.json_out)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text("[]\n", encoding="utf-8")
        print(f"[WARN] no questions found under {input_dir}")
        print(f"[OK] report: {out}")
        print(f"[OK] json: {json_out}")
        return

    uids = {
        str(uid).lower()
        for _, q in items
        for uid in (q.get("annotation_meta") or {}).get("source_paper_uids", [])
        if re.fullmatch(r"[0-9a-f]{16,40}", str(uid).lower())
    }
    kb_texts = load_kb_texts(resolve_kb_path(args.kb_db), uids)
    pdf_by_name, pdf_by_stem = load_pdf_texts(Path(args.pdf_dir))
    client = build_client(args.api_key, args.base_url, args.timeout)

    results = []
    for idx, (_, q) in enumerate(items, start=1):
        print(f"[JUDGE] {idx}/{len(items)} {q.get('id')}")
        source_excerpt = source_excerpt_for_question(q, kb_texts, pdf_by_name, pdf_by_stem)
        result = call_judge(client, args.model, q, source_excerpt)
        scores = result.get("scores") or {}
        if not result.get("overall"):
            result["overall"] = average_score(scores)
        result["level"] = q.get("difficulty_level", "")
        result["source_mode"] = (q.get("annotation_meta") or {}).get("source_mode", "")
        results.append(result)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(results, input_dir, args.model), encoding="utf-8")
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    avg = sum(float(r.get("overall") or 0) for r in results) / len(results) if results else 0.0
    print(f"[OK] report: {out}")
    print(f"[OK] json: {json_out}")
    print(f"[SUMMARY] n={len(results)} avg_overall={avg:.4f}")


if __name__ == "__main__":
    main()
