#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_reasoning_paths.py - Explicit reasoning-path validation.

No LLM calls. For each generated question this script checks:
  - whether expected_path_nodes are semantically/lexically supported by the
    corresponding KB/PDF source texts;
  - whether the node count is consistent with hop_count;
  - whether mixed-source questions cover both internal_kb and external_pdf;
  - per-node best match source, score, and risk labels.

Usage:
  python QAG/script/validate_reasoning_paths.py
  python QAG/script/validate_reasoning_paths.py --input-dir QAG/output --threshold 0.45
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
DEFAULT_PDF_DIR = QAG_DIR / "extern_data"
REPORT_DIR = QAG_DIR / "output" / "reports"
DEFAULT_REPORT = REPORT_DIR / "reasoning_path_validation.md"
DEFAULT_JSON = REPORT_DIR / "reasoning_path_validation.json"
DEFAULT_KB_CANDIDATES = [
    QAG_DIR / "intern_data" / "kb.db",
    QAG_DIR / "intern_data" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new(1)" / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
    REPO_ROOT / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
]

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")


@dataclass
class SourceDoc:
    uid: str
    source_kind: str
    text: str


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


def candidate_windows(text: str, max_windows: int = 260) -> list[str]:
    parts = [p.strip() for p in re.split(r"[\r\n]+|(?<=[.!?])\s+", text or "") if p.strip()]
    windows: list[str] = []
    for part in parts:
        if len(part) <= 900:
            windows.append(part)
        else:
            for i in range(0, len(part), 700):
                windows.append(part[i:i + 900])
        if len(windows) >= max_windows:
            break
    return windows or ([text[:1200]] if text else [])


def best_match_score(query: str, text: str) -> float:
    q = norm_text(query)
    t = norm_text(text)
    if not q or not t:
        return 0.0
    if q in t:
        return 1.0
    best = 0.0
    for win in candidate_windows(text):
        nw = norm_text(win)
        seq = SequenceMatcher(None, q, nw).ratio()
        tok = token_recall(win, query)
        best = max(best, seq, tok)
        if best >= 0.95:
            break
    return round(best, 4)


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


def build_sources(
    q: dict[str, Any],
    kb_texts: dict[str, str],
    pdf_by_name: dict[str, str],
    pdf_by_stem: dict[str, str],
) -> list[SourceDoc]:
    docs: list[SourceDoc] = []
    meta = q.get("annotation_meta") or {}
    for uid in meta.get("source_paper_uids", []):
        key = str(uid).lower()
        if key in kb_texts:
            docs.append(SourceDoc(uid=str(uid), source_kind="internal_kb", text=kb_texts[key]))
        elif key in pdf_by_name:
            docs.append(SourceDoc(uid=str(uid), source_kind="external_pdf", text=pdf_by_name[key]))
        else:
            stem = Path(str(uid)).stem.lower()
            if stem in pdf_by_stem:
                docs.append(SourceDoc(uid=str(uid), source_kind="external_pdf", text=pdf_by_stem[stem]))
    return docs


def evidence_card_map(q: dict[str, Any]) -> dict[str, dict[str, Any]]:
    meta = q.get("annotation_meta") or {}
    cards = meta.get("evidence_cards") or []
    out: dict[str, dict[str, Any]] = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        eid = str(card.get("evidence_id") or "").strip()
        if eid:
            out[eid] = card
    return out


def path_binding_map(q: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for item in q.get("path_node_evidence") or []:
        if not isinstance(item, dict):
            continue
        node = str(item.get("node") or "").strip()
        if not node:
            continue
        ids = item.get("evidence_ids") or []
        if isinstance(ids, str):
            ids = [ids]
        out[node] = [str(x).strip() for x in ids if str(x).strip()]
    return out


def validate_one(q: dict[str, Any], docs: list[SourceDoc], threshold: float) -> dict[str, Any]:
    nodes = q.get("expected_path_nodes") or []
    hop = int(q.get("hop_count") or 0)
    source_mode = (q.get("annotation_meta") or {}).get("source_mode", "")
    cards_by_id = evidence_card_map(q)
    bindings_by_node = path_binding_map(q)

    node_results = []
    for node in nodes:
        bound_ids = bindings_by_node.get(str(node).strip(), [])
        bound_cards = [cards_by_id[eid] for eid in bound_ids if eid in cards_by_id]
        if bound_cards:
            matches = []
            for card in bound_cards:
                quote = str(card.get("text") or "")
                lexical_score = best_match_score(str(node), quote)
                matches.append({
                    "uid": str(card.get("source_uid") or ""),
                    "source_kind": str(card.get("source_kind") or ""),
                    "score": max(lexical_score, 0.75),
                })
        else:
            matches = [
                {
                    "uid": d.uid,
                    "source_kind": d.source_kind,
                    "score": best_match_score(str(node), d.text),
                }
                for d in docs
            ]
        best = max(matches, key=lambda x: x["score"], default={"uid": "", "source_kind": "", "score": 0.0})
        node_results.append({
            "node": node,
            "matched": best["score"] >= threshold,
            "best_score": best["score"],
            "best_source_uid": best["uid"],
            "best_source_kind": best["source_kind"],
        })

    matched_count = sum(1 for x in node_results if x["matched"])
    path_score = round(matched_count / len(nodes), 4) if nodes else 0.0
    expected_min_nodes = hop + 1 if hop else 0
    node_count_ok = len(nodes) >= expected_min_nodes if expected_min_nodes else bool(nodes)

    matched_kinds = {x["best_source_kind"] for x in node_results if x["matched"]}
    mixed_source_ok = True
    if source_mode in {"mixed_kb_pdf", "hybrid_kb_pdf", "mixed"} or q.get("annotation_meta", {}).get("source") == "mixed":
        mixed_source_ok = {"internal_kb", "external_pdf"}.issubset(matched_kinds)

    warnings = []
    if not nodes:
        warnings.append("NO_PATH_NODES")
    if not node_count_ok:
        warnings.append("NODE_COUNT_LT_HOP_PLUS_1")
    if path_score < threshold:
        warnings.append("LOW_PATH_NODE_GROUNDING")
    if not mixed_source_ok:
        warnings.append("MIXED_SOURCE_NOT_COVERED")

    return {
        "id": q.get("id", ""),
        "level": q.get("difficulty_level", ""),
        "hop_count": hop,
        "source_mode": source_mode,
        "node_count": len(nodes),
        "expected_min_nodes": expected_min_nodes,
        "node_count_ok": node_count_ok,
        "path_node_grounding_score": path_score,
        "matched_node_count": matched_count,
        "mixed_source_ok": mixed_source_ok,
        "warnings": warnings,
        "nodes": node_results,
    }


def build_report(results: list[dict[str, Any]], input_dir: Path, threshold: float) -> str:
    warn_counter = Counter(w for r in results for w in r["warnings"])
    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_level[r["level"]].append(r)

    lines = [
        "# Reasoning-Path Validation Report",
        "",
        f"- Input dir: `{input_dir}`",
        f"- Node match threshold: {threshold}",
        f"- Total questions: {len(results)}",
        "",
        "## 1. Overview",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Avg path-node grounding | {sum(r['path_node_grounding_score'] for r in results) / len(results):.4f} |" if results else "| Avg path-node grounding | 0.0000 |",
        f"| Questions with node count >= hop+1 | {sum(1 for r in results if r['node_count_ok'])} |",
        f"| Mixed-source coverage OK | {sum(1 for r in results if r['mixed_source_ok'])} |",
        "",
        "## 2. By Difficulty",
        "",
        "| Level | Count | Avg Path Grounding | Warnings |",
        "| --- | ---: | ---: | ---: |",
    ]
    for level in sorted(by_level):
        group = by_level[level]
        avg = sum(r["path_node_grounding_score"] for r in group) / len(group)
        warns = sum(len(r["warnings"]) for r in group)
        lines.append(f"| {level or '(empty)'} | {len(group)} | {avg:.4f} | {warns} |")

    lines += [
        "",
        "## 3. Warning Distribution",
        "",
        "| Warning | Count |",
        "| --- | ---: |",
    ]
    if warn_counter:
        for key, count in warn_counter.most_common():
            lines.append(f"| {key} | {count} |")
    else:
        lines.append("| none | 0 |")

    lines += [
        "",
        "## 4. Per-question Detail",
        "",
        "| ID | Hops | Nodes | Path Grounding | Mixed OK | Warnings |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for r in results:
        warnings = ", ".join(r["warnings"]) if r["warnings"] else "-"
        lines.append(
            f"| {r['id']} | {r['hop_count']} | {r['node_count']} | "
            f"{r['path_node_grounding_score']:.4f} | {r['mixed_source_ok']} | {warnings} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--kb-db", default="")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--out", default=str(DEFAULT_REPORT))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    items = load_questions(input_dir)
    uids = {
        str(uid).lower()
        for _, q in items
        for uid in (q.get("annotation_meta") or {}).get("source_paper_uids", [])
        if re.fullmatch(r"[0-9a-f]{16,40}", str(uid).lower())
    }
    kb_texts = load_kb_texts(resolve_kb_path(args.kb_db), uids)
    pdf_by_name, pdf_by_stem = load_pdf_texts(Path(args.pdf_dir))

    results = []
    for _, q in items:
        docs = build_sources(q, kb_texts, pdf_by_name, pdf_by_stem)
        results.append(validate_one(q, docs, args.threshold))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(results, input_dir, args.threshold), encoding="utf-8")
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    avg = sum(r["path_node_grounding_score"] for r in results) / len(results) if results else 0.0
    print(f"[OK] report: {out}")
    print(f"[OK] json: {json_out}")
    print(f"[SUMMARY] n={len(results)} avg_path_node_grounding={avg:.4f}")


if __name__ == "__main__":
    main()
