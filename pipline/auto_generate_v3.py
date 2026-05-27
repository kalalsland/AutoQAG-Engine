#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QAG end-to-end question generation pipeline.

This is the public entry for automatic question generation. Experts only need
to put PDFs into QAG/extern_data. Internal papers are read from kb.db when the
source mode requires the internal knowledge base.

Examples:
  # External PDF only, expert provides PDFs, generate 2 questions per domain.
  python QAG/pipline/auto_generate_v3.py --source external --hops 4 --domains FABS,HCFG,MECH,POPT --num-per-domain 2

  # Internal KB only, 1-hop factual questions.
  python QAG/pipline/auto_generate_v3.py --source internal --hops 1 --paper-range 1 --num-per-domain 2

  # Mixed KB + external PDFs, 3-hop synthesis questions.
  python QAG/pipline/auto_generate_v3.py --source mixed --hops 3 --paper-range 2-3 --num-per-domain 3

  # Plan only, no LLM call.
  python QAG/pipline/auto_generate_v3.py --source mixed --hops 1,2,3 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

QAG_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = QAG_DIR.parent
EXTERN_DATA_DIR = QAG_DIR / "extern_data"
INTERN_DATA_DIR = QAG_DIR / "intern_data"
OUTPUT_DIR = QAG_DIR / "output"

DEFAULT_KB_CANDIDATES = [
    INTERN_DATA_DIR / "kb.db",
    INTERN_DATA_DIR / "kb_mvp" / "data" / "kb.db",
    PROJECT_ROOT / "literature_knowledge_extractor_new(1)" / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
    PROJECT_ROOT / "literature_knowledge_extractor_new" / "kb_mvp" / "data" / "kb.db",
    PROJECT_ROOT / "kb_mvp" / "data" / "kb.db",
]

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_LLM_URL = os.environ.get("QAG_LLM_BASE_URL", "")
DEFAULT_LLM_MODEL = os.environ.get("QAG_LLM_MODEL", "gpt-4o")
DEFAULT_API_KEY = os.environ.get("QAG_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"

DOMAIN_NAME = {
    "FABS": "工艺制备",
    "HCFG": "形态构型",
    "MECH": "物理机理",
    "POPT": "参数优化",
}
DOMAINS = list(DOMAIN_NAME)

DOMAIN_CLASSIFY_KWS: dict[str, list[str]] = {
    "FABS": ["fabricat", "print", "lithograph", "deposit", "screen",
             "inkjet", "etch", "pvd", "sputt", "chemical vapor", "electroplat"],
    "HCFG": ["radome", "conformal", "flexible", "wearable", "curved",
             "low-rcs", "low rcs", "windshield", "stealth", "aircraft", "shape"],
    "MECH": ["mechanism", "resonan", "circuit model", "absorption band",
             "physic", "bic", "bound state", "equivalent circuit", "lumped",
             "loss mechanism"],
    "POPT": ["tunable", "reconfigurable", "optim", "polarization", "phase",
             "parameter", "active", "dynamic", "switchable", "programmable"],
}

TOPIC_KWS = [
    "frequency selective surface", "frequency-selective surface",
    "rasorber", "metamaterial absorber", "fss",
    "metasurface absorb", "absorptive transmissive",
    "electromagnetic absorb", "microwave absorb",
]

QUESTION_TYPE_BY_HOP = {
    1: "factual",
    2: "multi_hop",
    3: "synthesis",
    4: "creative",
}

QUESTION_TYPE_NAME = {
    "factual": "简单事实检索",
    "multi_hop": "多跳逻辑推理",
    "synthesis": "主题概括类",
    "creative": "创新发散题目",
}

QUESTION_TYPE_TO_LEVEL = {
    "factual": "L1",
    "multi_hop": "L2",
    "synthesis": "L3",
    "creative": "L4",
}

QUESTION_TYPE_ALIASES = {
    "factual": "factual",
    "fact": "factual",
    "L1": "factual",
    "l1": "factual",
    "multi_hop": "multi_hop",
    "multihop": "multi_hop",
    "reasoning": "multi_hop",
    "L2": "multi_hop",
    "l2": "multi_hop",
    "synthesis": "synthesis",
    "summary": "synthesis",
    "theme": "synthesis",
    "L3": "synthesis",
    "l3": "synthesis",
    "creative": "creative",
    "innovation": "creative",
    "divergent": "creative",
    "L4": "creative",
    "l4": "creative",
}

DEFAULT_INTENTS = [
    "mechanism",
    "optimization",
    "parameter_effect",
    "fabrication",
    "evolution_summary",
]

SOURCE_ALIASES = {
    "internal": "internal",
    "intern": "internal",
    "内部": "internal",
    "kb": "internal",
    "external": "external",
    "extern": "external",
    "外部": "external",
    "pdf": "external",
    "mixed": "mixed",
    "mix": "mixed",
    "混合": "mixed",
}


@dataclass
class Paper:
    uid: str
    title: str
    text: str
    source_kind: str
    domain: str
    file_name: str = ""


@dataclass
class EvidenceCard:
    evidence_id: str
    source_uid: str
    source_kind: str
    source_title: str
    source_file: str
    exact_quote: str


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def parse_csv(value: str, allowed: set[str] | None = None) -> list[str]:
    items = [x.strip() for x in re.split(r"[,，]", value or "") if x.strip()]
    if allowed:
        bad = [x for x in items if x not in allowed]
        if bad:
            raise ValueError(f"Unsupported values: {bad}; allowed={sorted(allowed)}")
    return items


def parse_hops(value: str) -> list[int]:
    hops = []
    for item in parse_csv(value):
        h = int(item)
        if h < 1:
            raise ValueError("hop length must be >= 1")
        hops.append(h)
    return hops


def parse_question_types(value: str) -> list[str]:
    if not value:
        return []
    out: list[str] = []
    for item in parse_csv(value):
        qtype = QUESTION_TYPE_ALIASES.get(item, item)
        if qtype not in QUESTION_TYPE_TO_LEVEL:
            allowed = sorted(set(QUESTION_TYPE_ALIASES) | set(QUESTION_TYPE_TO_LEVEL))
            raise ValueError(f"Unsupported question type: {item}; allowed={allowed}")
        out.append(qtype)
    return out


def parse_range(value: str, hop: int) -> tuple[int, int]:
    if not value or value.lower() == "auto":
        if hop == 1:
            return 1, 1
        if hop == 2:
            return 2, 3
        return 3, 3
    value = value.replace("~", "-").replace("至", "-").replace("到", "-")
    if "-" in value:
        a, b = [int(x.strip()) for x in value.split("-", 1)]
    else:
        a = b = int(value)
    if a < 1 or b < a:
        raise ValueError(f"Invalid paper range: {value}")
    return a, b


def resolve_kb_path(arg_path: str | None) -> Path | None:
    if arg_path:
        p = Path(arg_path).expanduser()
        return p.resolve() if p.exists() else p
    env_path = os.environ.get("QAG_KB_DB")
    if env_path:
        p = Path(env_path).expanduser()
        return p.resolve() if p.exists() else p
    return next((p for p in DEFAULT_KB_CANDIDATES if p.exists()), None)


def classify_domain(text: str) -> str | None:
    t = (text or "").lower()
    best_domain, best_score = None, 0
    for domain, kws in DOMAIN_CLASSIFY_KWS.items():
        score = sum(1 for kw in kws if kw in t)
        if score > best_score:
            best_domain, best_score = domain, score
    return best_domain if best_score > 0 else None


def build_llm(api_key: str, base_url: str, timeout: float = 180):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


def fix_json(raw: str) -> str:
    out, in_str, esc = [], False, False
    for ch in raw:
        if esc:
            out.append(ch)
            esc = False
            continue
        if ch == "\\":
            out.append(ch)
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str and ch == "\n":
            out.append("\\n")
            continue
        if in_str and ch == "\r":
            out.append("\\r")
            continue
        if in_str and ch == "\t":
            out.append("\\t")
            continue
        out.append(ch)
    return "".join(out)


def llm_call_json(llm, model: str, system: str, user: str, max_tokens: int = 5000) -> dict:
    prompt = (
        user
        + "\n\n【严格格式要求】只输出一个合法 JSON 对象，不含 Markdown 围栏或说明文字。"
          "字符串内双引号必须转义，JSON 必须完整闭合。"
    )
    for attempt in range(3):
        resp = llm.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=0.25 + 0.1 * attempt,
            max_tokens=max_tokens,
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            raw = m.group(0)
        for candidate in (raw, fix_json(raw)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
        print(f"  [RETRY] JSON parse failed ({attempt + 1}/3)")
    return {}


# ---------------------------------------------------------------------------
# Internal KB loading
# ---------------------------------------------------------------------------

def get_paper_summary(conn: sqlite3.Connection, paper_id: str, title: str, max_chars: int = 2400) -> str:
    rows = conn.execute(
        "SELECT field_type, content FROM paper_chunks WHERE paper_id=?",
        (paper_id,),
    ).fetchall()
    chunks = {r[0]: r[1] for r in rows}
    parts = [f"【标题】{title}"]
    for field, label in [
        ("problem_context", "问题背景"),
        ("physical_mechanism", "物理机理"),
        ("design_method", "设计方法"),
        ("influence_analysis", "参数影响"),
        ("fabrication_process", "工艺过程"),
        ("design_optimization_logic", "优化逻辑"),
    ]:
        text = (chunks.get(field) or "").strip()
        if text:
            parts.append(f"[{label}] {text[:500]}")
    return "\n".join(parts)[:max_chars]


def load_internal_pool(kb_path: Path | None) -> tuple[sqlite3.Connection | None, dict[str, list[Paper]], list[Paper]]:
    if not kb_path or not kb_path.exists():
        return None, {d: [] for d in DOMAINS}, []

    conn = sqlite3.connect(str(kb_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT paper_id, title FROM papers_metadata WHERE domains LIKE '%PJLab%'"
    ).fetchall()
    topic_rows = [
        (r["paper_id"], r["title"] or "")
        for r in rows
        if any(kw in (r["title"] or "").lower() for kw in TOPIC_KWS)
    ]

    groups: dict[str, list[Paper]] = {d: [] for d in DOMAINS}
    fallback: list[Paper] = []
    for pid, title in topic_rows:
        domain = classify_domain(title)
        paper = Paper(
            uid=pid,
            title=title,
            text=get_paper_summary(conn, pid, title),
            source_kind="internal_kb",
            domain=domain or "MECH",
        )
        if domain:
            groups[domain].append(paper)
        else:
            fallback.append(paper)
    random.Random(999).shuffle(fallback)
    return conn, groups, fallback


# ---------------------------------------------------------------------------
# External PDF loading
# ---------------------------------------------------------------------------

def load_external_pdfs(pdf_dir: Path) -> dict[str, list[Paper]]:
    groups: dict[str, list[Paper]] = {d: [] for d in DOMAINS}
    try:
        import fitz
    except Exception as exc:
        print(f"  [WARN] PyMuPDF unavailable, external PDFs cannot be read: {exc}")
        return groups

    if not pdf_dir.exists():
        print(f"  [WARN] external PDF dir not found: {pdf_dir}")
        return groups

    for pdf in sorted(pdf_dir.glob("*.pdf")):
        try:
            data = pdf.read_bytes()
            if not data.startswith(b"%PDF"):
                continue
            doc = fitz.open(stream=data, filetype="pdf")
            text = "\n".join(doc[i].get_text() for i in range(min(10, len(doc))))
            doc.close()
            title = ""
            for line in [x.strip() for x in text.splitlines()[:40] if x.strip()]:
                if len(line) > 18 and not line.lower().startswith(("abstract", "doi", "author", "ieee")):
                    title = line[:220]
                    break
            title = title or pdf.stem
            domain = classify_domain(title) or classify_domain(pdf.stem) or "MECH"
            groups[domain].append(Paper(
                uid=pdf.name,
                title=title,
                text=f"【PDF文件】{pdf.name}\n【标题】{title}\n{text[:5000]}",
                source_kind="external_pdf",
                domain=domain,
                file_name=pdf.name,
            ))
        except Exception as exc:
            print(f"  [SKIP] {pdf.name}: {exc}")

    all_papers = [p for ps in groups.values() for p in ps]
    for domain in DOMAINS:
        if not groups[domain] and all_papers:
            groups[domain] = list(all_papers)
    return groups


def choose(pool: list[Paper], n: int, rng: random.Random, used: set[str], allow_reuse: bool = True) -> list[Paper]:
    candidates = [p for p in pool if p.uid not in used]
    if len(candidates) < n and allow_reuse:
        candidates = list(pool)
    if not candidates:
        return []
    picked = rng.sample(candidates, min(n, len(candidates)))
    used.update(p.uid for p in picked)
    return picked


# ---------------------------------------------------------------------------
# Evidence card extraction
# ---------------------------------------------------------------------------

def normalize_evidence_ids(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return []


# ---------------------------------------------------------------------------
# Prompting and output
# ---------------------------------------------------------------------------

def level_from_hop(hop: int) -> str:
    return f"L{min(hop, 4)}"


def level_from_question_type(qtype: str, hop: int) -> str:
    return QUESTION_TYPE_TO_LEVEL.get(qtype, level_from_hop(hop))


def question_type_from_hop(hop: int) -> str:
    return QUESTION_TYPE_BY_HOP.get(hop, "creative")


def source_mode(source: str) -> str:
    return {"internal": "internal_kb", "external": "external_pdf_only", "mixed": "mixed_kb_pdf"}[source]


NUMERIC_ANCHOR_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:\s*[-~]\s*[-+]?\d+(?:\.\d+)?)?\s*"
    r"(?:GHz|MHz|kHz|Hz|dB|dBi|mm|cm|m|nm|um|K|%|rad|deg)?",
    re.I,
)

EVIDENCE_SHARED_KWS = [
    "frequency", "selective", "surface", "fss", "rasorber", "absorber",
    "metasurface", "transmission", "absorption", "reflection", "polarization",
    "bandwidth", "passband", "stopband", "unit cell", "equivalent circuit",
    "switchable", "tunable", "reconfigurable", "rcs", "radome",
]


def compact_text(text: str, max_chars: int = 700) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_chars].rstrip()


def split_evidence_units(text: str, max_units: int = 260) -> list[str]:
    raw_parts = re.split(r"[\r\n]+|(?<=[.!?;])\s+", text or "")
    units: list[str] = []
    for part in raw_parts:
        part = compact_text(part, 900)
        if len(part) < 45:
            continue
        if len(part) <= 650:
            units.append(part)
        else:
            for i in range(0, len(part), 520):
                chunk = compact_text(part[i:i + 650], 650)
                if len(chunk) >= 45:
                    units.append(chunk)
        if len(units) >= max_units:
            break
    return units


def evidence_score(text: str, domain: str, intent: str) -> float:
    low = text.lower()
    kws = EVIDENCE_SHARED_KWS + DOMAIN_CLASSIFY_KWS.get(domain, []) + [intent.replace("_", " ")]
    score = sum(1.0 for kw in kws if kw and kw.lower() in low)
    score += min(len(NUMERIC_ANCHOR_RE.findall(text)), 4) * 1.2
    if any(kw in low for kw in ("result", "measured", "simulated", "design", "proposed", "shows")):
        score += 1.0
    return score


def build_evidence_cards(
    papers: list[Paper],
    *,
    domain: str,
    intent: str,
    hop: int,
    max_cards: int | None = None,
) -> list[EvidenceCard]:
    max_cards = max_cards or (8 if hop <= 2 else 12)
    candidates: list[tuple[float, int, int, Paper, str]] = []
    for p_idx, paper in enumerate(papers):
        units = split_evidence_units(paper.text)
        for u_idx, unit in enumerate(units):
            windows = [unit]
            if u_idx + 1 < len(units):
                windows.append(compact_text(unit + " " + units[u_idx + 1], 750))
            for window in windows:
                if len(window) < 65:
                    continue
                score = evidence_score(window, domain, intent)
                if score <= 0:
                    continue
                candidates.append((score, p_idx, u_idx, paper, window))

    selected: list[tuple[float, int, int, Paper, str]] = []
    seen_quotes: set[str] = set()
    seen_sources: set[str] = set()

    for candidate in sorted(candidates, key=lambda x: x[0], reverse=True):
        _, _, _, paper, quote = candidate
        key = compact_text(quote, 160).lower()
        if key in seen_quotes:
            continue
        if paper.uid not in seen_sources:
            selected.append(candidate)
            seen_quotes.add(key)
            seen_sources.add(paper.uid)
        if len(selected) >= min(len(papers), max_cards):
            break

    for candidate in sorted(candidates, key=lambda x: x[0], reverse=True):
        _, _, _, _, quote = candidate
        key = compact_text(quote, 160).lower()
        if key in seen_quotes:
            continue
        selected.append(candidate)
        seen_quotes.add(key)
        if len(selected) >= max_cards:
            break

    cards: list[EvidenceCard] = []
    for idx, (_, _, _, paper, quote) in enumerate(selected, start=1):
        cards.append(EvidenceCard(
            evidence_id=f"EV-{idx:03d}",
            source_uid=paper.uid,
            source_kind=paper.source_kind,
            source_title=paper.title,
            source_file=paper.file_name,
            exact_quote=compact_text(quote, 760),
        ))
    return cards


def evidence_card_to_dict(card: EvidenceCard) -> dict[str, str]:
    return {
        "evidence_id": card.evidence_id,
        "source_uid": card.source_uid,
        "source_kind": card.source_kind,
        "source": card.source_title,
        "source_file": card.source_file,
        "text": card.exact_quote,
        "chunk_type": "evidence_card",
    }


def render_evidence_cards(cards: list[EvidenceCard]) -> str:
    if not cards:
        return "(no evidence cards extracted)"
    lines = []
    for card in cards:
        title = compact_text(card.source_title, 160)
        lines.append(
            f"[{card.evidence_id}] source_kind={card.source_kind}; "
            f"source_uid={card.source_uid}; title={title}\n"
            f"quote: {card.exact_quote}"
        )
    return "\n\n".join(lines)


def as_string_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value).strip()] if str(value).strip() else []


def normalize_path_nodes(llm_result: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    nodes: list[str] = []
    bindings: list[dict[str, Any]] = []
    raw_nodes = llm_result.get("expected_path_nodes") or []
    if not isinstance(raw_nodes, list):
        raw_nodes = [raw_nodes]
    for item in raw_nodes:
        if isinstance(item, dict):
            node = str(item.get("node") or item.get("name") or item.get("text") or "").strip()
            evidence_ids = as_string_list(item.get("evidence_ids") or item.get("gold_evidence_ids"))
        else:
            node = str(item).strip()
            evidence_ids = []
        if node:
            nodes.append(node)
            bindings.append({"node": node, "evidence_ids": evidence_ids})

    extra = llm_result.get("path_node_evidence") or []
    if isinstance(extra, list):
        by_node = {b["node"]: b for b in bindings}
        for item in extra:
            if not isinstance(item, dict):
                continue
            node = str(item.get("node") or item.get("name") or "").strip()
            evidence_ids = as_string_list(item.get("evidence_ids"))
            if not node:
                continue
            if node not in by_node:
                nodes.append(node)
                by_node[node] = {"node": node, "evidence_ids": []}
                bindings.append(by_node[node])
            existing = by_node[node]["evidence_ids"]
            by_node[node]["evidence_ids"] = list(dict.fromkeys(existing + evidence_ids))
    return nodes, bindings


def assemble_question(
    *,
    qid: str,
    source: str,
    domain: str,
    hop: int,
    intent: str,
    papers: list[Paper],
    model: str,
    llm_result: dict[str, Any],
    evidence_cards: list[EvidenceCard] | None = None,
) -> dict[str, Any]:
    qtype = llm_result.get("question_type") or question_type_from_hop(hop)
    level = level_from_question_type(qtype, hop)
    path_nodes, path_node_evidence = normalize_path_nodes(llm_result)
    evidence_cards = evidence_cards or []
    card_map = {c.evidence_id: c for c in evidence_cards}
    valid_ids = set(card_map)

    for binding in path_node_evidence:
        binding["evidence_ids"] = [eid for eid in binding.get("evidence_ids", []) if eid in valid_ids]

    gold_ids = as_string_list(llm_result.get("gold_evidence_ids"))
    if not gold_ids:
        for binding in path_node_evidence:
            gold_ids.extend(binding.get("evidence_ids", []))
    gold_ids = list(dict.fromkeys(eid for eid in gold_ids if eid in valid_ids))

    gold_evidence = [evidence_card_to_dict(card_map[eid]) for eid in gold_ids]
    if not gold_evidence:
        for i, text in enumerate(llm_result.get("gold_evidence_texts", [])):
            gold_evidence.append({
                "text": text,
                "source": papers[min(i, len(papers) - 1)].title if papers else "",
                "source_kind": papers[min(i, len(papers) - 1)].source_kind if papers else "",
                "chunk_type": "paragraph",
            })

    return {
        "id": qid,
        "task_type": "kgqa_question_generation",
        "domain": domain,
        "domain_name": DOMAIN_NAME[domain],
        "difficulty_level": level,
        "difficulty_name": f"{level}-{QUESTION_TYPE_NAME.get(qtype, qtype)}",
        "difficulty": {"L1": "easy", "L2": "medium", "L3": "hard", "L4": "expert"}[level],
        "intent": llm_result.get("intent", intent),
        "hop_count": int(llm_result.get("hop_count", hop)),
        "question_type": qtype,
        "question": llm_result.get("question", ""),
        "recommended_papers": [p.title for p in papers],
        "expected_path_nodes": path_nodes,
        "path_node_evidence": path_node_evidence,
        "evidence_schema": llm_result.get("evidence_schema", []),
        "reasoning_chain": llm_result.get("reasoning_chain", []),
        "expected_key_relations": llm_result.get("expected_key_relations", []),
        "gold_evidence": gold_evidence,
        "ground_truth": {
            "answer": llm_result.get("ground_truth_answer", ""),
            "key_points": llm_result.get("key_points", []),
            "acceptable_variants": [],
        },
        "annotation_meta": {
            "generated_by": "QAG/pipline/auto_generate_v3.py",
            "model": model,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source": source,
            "source_mode": source_mode(source),
            "source_paper_uids": [p.uid for p in papers],
            "source_file_names": [p.file_name for p in papers if p.file_name],
            "evidence_cards": [evidence_card_to_dict(c) for c in evidence_cards],
            "annotation_notes": "Generated by standalone QAG pipeline with evidence-card grounding.",
        },
    }


def build_prompt(
    *,
    source: str,
    domain: str,
    hop: int,
    question_type: str | None = None,
    intent: str,
    papers: list[Paper],
) -> tuple[str, str, list[EvidenceCard]]:
    qtype = question_type or question_type_from_hop(hop)
    evidence_cards = build_evidence_cards(papers, domain=domain, intent=intent, hop=hop, max_cards=8)
    source_desc = {
        "internal": "Only use internal KB evidence cards.",
        "external": "Only use expert PDF evidence cards. Internal KB coverage is not required.",
        "mixed": "Use both internal KB and expert PDF evidence cards.",
    }[source]
    mixed_rule = (
        "For mixed source, select at least one internal_kb evidence ID and one external_pdf evidence ID."
        if source == "mixed"
        else "No mixed-source coverage requirement."
    )
    source_overview = "\n".join(
        f"- {p.source_kind}: {p.uid} | {compact_text(p.title, 140)}"
        for p in papers
    )
    system = (
        "You write Chinese KGQA benchmark questions for electromagnetic metamaterials, "
        "frequency selective surfaces, absorbers, rasorbers, and microwave devices. "
        "Return one compact valid JSON object only. Do not use markdown."
    )
    user = f"""Generate one Chinese benchmark question.

Parameters:
- domain: {domain}
- source: {source}; {source_desc}
- hop_count: {hop}
- question_type: {qtype}
- intent: {intent}

Selected materials:
{source_overview}

Evidence cards:
{render_evidence_cards(evidence_cards)}

Hard rules:
1. Use only evidence IDs from the evidence cards.
2. Do not copy or invent long evidence text. Only return evidence IDs.
3. expected_path_nodes must have about hop_count + 1 nodes.
4. Each path node must be linked to evidence_ids.
5. {mixed_rule}
6. Numeric values in the answer must come from evidence cards or be clearly calculated.
7. For synthesis questions, ask for trend/route/comparison/limitation summary.
8. For creative questions, ask for a design proposal under concrete constraints plus risk analysis.

Return exactly this JSON shape:
{{
  "question": "中文题目",
  "intent": "{intent}",
  "hop_count": {hop},
  "question_type": "{qtype}",
  "expected_path_nodes": [
    {{"node": "节点1", "evidence_ids": ["EV-001"]}},
    {{"node": "节点2", "evidence_ids": ["EV-002"]}}
  ],
  "path_node_evidence": [
    {{"node": "节点1", "evidence_ids": ["EV-001"]}},
    {{"node": "节点2", "evidence_ids": ["EV-002"]}}
  ],
  "expected_key_relations": ["FIELD_RELATED", "MECHANISM_EXPLAINS"],
  "ground_truth_answer": "中文标准答案",
  "key_points": ["要点1", "要点2", "要点3"],
  "gold_evidence_ids": ["EV-001", "EV-002"]
}}"""
    return system, user, evidence_cards


def save_question(q: dict[str, Any], output_dir: Path) -> Path:
    level = q["difficulty_level"]
    qtype = q.get("question_type", "")
    subdir = output_dir / f"{level}_{QUESTION_TYPE_NAME.get(qtype, qtype)}"
    subdir.mkdir(parents=True, exist_ok=True)
    out = subdir / f"{q['id']}.json"
    out.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def write_manifest(output_dir: Path, records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_args = vars(args).copy()
    if "api_key" in safe_args:
        safe_args["api_key"] = "[REDACTED]"
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "args": safe_args,
        "count": len(records),
        "question_ids": [r["id"] for r in records],
    }
    (output_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def next_question_index(output_dir: Path) -> int:
    max_idx = 0
    if not output_dir.exists():
        return 1
    for fp in output_dir.rglob("*.json"):
        lowered_parts = {part.lower() for part in fp.parts}
        if fp.name == "generation_manifest.json" or "reports" in fp.parts or any("backup" in part for part in lowered_parts):
            continue
        match = re.search(r"-(\d{3,})\.json$", fp.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def generate(args: argparse.Namespace) -> list[dict[str, Any]]:
    source = SOURCE_ALIASES[args.source]
    domains = parse_csv(args.domains, set(DOMAINS))
    hops = parse_hops(args.hops)
    explicit_question_types = parse_question_types(args.question_types)
    intents = parse_csv(args.intents) if args.intents else DEFAULT_INTENTS
    output_dir = Path(args.output_dir).resolve() if args.output_dir else OUTPUT_DIR

    kb_path = resolve_kb_path(args.kb_db)

    banner("QAG pipeline configuration")
    print(f"  QAG root:      {QAG_DIR}")
    print(f"  source:        {source}")
    print(f"  domains:       {domains}")
    print(f"  hops:          {hops}")
    print(f"  qtypes:        {explicit_question_types or '(auto by hop, legacy mode)'}")
    print(f"  paper range:   {args.paper_range}")
    print(f"  num/domain:    {args.num_per_domain}")
    print(f"  external PDFs: {args.extern_dir}")
    print(f"  kb.db:         {kb_path if kb_path else '(not used/found)'}")
    print(f"  output:        {output_dir}")
    if args.dry_run:
        print("  dry run:       yes")

    internal_conn = None
    internal_groups = {d: [] for d in DOMAINS}
    fallback_internal: list[Paper] = []
    if source in {"internal", "mixed"}:
        internal_conn, internal_groups, fallback_internal = load_internal_pool(kb_path)
        if not internal_conn:
            raise FileNotFoundError(
                "Internal source requested but kb.db was not found. "
                "Pass --kb-db or set QAG_KB_DB, or copy kb.db into QAG/intern_data/."
            )
        for d in DOMAINS:
            print(f"  internal {d}: {len(internal_groups[d])} papers")

    external_groups = {d: [] for d in DOMAINS}
    if source in {"external", "mixed"}:
        external_groups = load_external_pdfs(Path(args.extern_dir))
        for d in DOMAINS:
            print(f"  external {d}: {len(external_groups[d])} PDFs")

    if not args.dry_run and not args.llm_base_url:
        raise ValueError(
            "LLM base URL is not configured. "
            "Set the QAG_LLM_BASE_URL environment variable or pass --llm-base-url."
        )
    llm = None if args.dry_run else build_llm(args.api_key, args.llm_base_url, args.timeout)
    rng = random.Random(args.seed)
    used_internal: set[str] = set()
    used_external: set[str] = set()
    records: list[dict[str, Any]] = []
    q_index = args.start_index if args.start_index > 0 else next_question_index(output_dir)

    for hop in hops:
        low, high = parse_range(args.paper_range, hop)
        question_types_for_hop = explicit_question_types or [question_type_from_hop(hop)]
        for domain in domains:
            for local_idx in range(1, args.num_per_domain + 1):
                n_docs = rng.randint(low, high)
                papers: list[Paper] = []
                if source == "internal":
                    pool = internal_groups[domain] or fallback_internal
                    papers = choose(pool, n_docs, rng, used_internal)
                elif source == "external":
                    pool = external_groups[domain]
                    papers = choose(pool, n_docs, rng, used_external)
                else:
                    n_pdf = max(1, min(args.external_per_question, n_docs - 1))
                    n_kb = max(1, n_docs - n_pdf)
                    kb_pool = internal_groups[domain] or fallback_internal
                    pdf_pool = external_groups[domain]
                    papers = (
                        choose(kb_pool, n_kb, rng, used_internal)
                        + choose(pdf_pool, n_pdf, rng, used_external)
                    )
                if not papers:
                    print(f"  [SKIP] {domain} hop={hop}: no usable source material")
                    continue

                qtype = question_types_for_hop[(len(records)) % len(question_types_for_hop)]
                intent = intents[(len(records)) % len(intents)]
                qid = f"{domain}-H{hop}-{q_index:03d}"
                print(f"  [PLAN] {qid} source={source} domain={domain} hop={hop} qtype={qtype} docs={len(papers)} intent={intent}")
                for p in papers:
                    print(f"         - {p.source_kind}: {p.uid} | {p.title[:90]}")
                if args.dry_run:
                    q_index += 1
                    continue

                system, prompt, evidence_cards = build_prompt(
                    source=source,
                    domain=domain,
                    hop=hop,
                    question_type=qtype,
                    intent=intent,
                    papers=papers,
                )
                t0 = time.time()
                result = llm_call_json(llm, args.llm_model, system, prompt)
                if not result or not result.get("question"):
                    print(f"  [WARN] {qid}: LLM returned empty/invalid JSON")
                    continue
                result["question_type"] = qtype
                result["hop_count"] = hop
                q = assemble_question(
                    qid=qid,
                    source=source,
                    domain=domain,
                    hop=hop,
                    intent=intent,
                    papers=papers,
                    model=args.llm_model,
                    llm_result=result,
                    evidence_cards=evidence_cards,
                )
                out = save_question(q, output_dir)
                records.append(q)
                q_index += 1
                print(f"  [SAVE] {out} ({time.time() - t0:.1f}s)")

    if not args.dry_run:
        write_manifest(output_dir, records, args)
    if internal_conn:
        internal_conn.close()
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone QAG question generation pipeline")
    parser.add_argument(
        "--source",
        default="mixed",
        choices=sorted(SOURCE_ALIASES),
        help="data source: internal (KB only), external (PDF only), or mixed",
    )
    parser.add_argument("--hops", default="1,2,3", help="hop lengths, e.g. 1 or 1,2,3 or 4")
    parser.add_argument("--paper-range", default="auto", help="papers per question, e.g. 1, 2-3, auto")
    parser.add_argument("--external-per-question", type=int, default=1, help="min external PDFs per question in mixed mode")
    parser.add_argument("--domains", default="FABS,HCFG,MECH,POPT", help="comma-separated domain codes")
    parser.add_argument("--num-per-domain", type=int, default=1, help="questions per domain per hop")
    parser.add_argument("--intents", default="", help="intent sequence (comma-separated); default: auto-rotate")
    parser.add_argument("--extern-dir", default=str(EXTERN_DATA_DIR), help="expert PDF directory")
    parser.add_argument("--kb-db", default="", help="internal kb.db path; default: auto-search QAG/intern_data")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="question output directory")
    parser.add_argument("--start-index", type=int, default=0, help="starting question index; 0 = auto-increment from existing")
    parser.add_argument("--question-types", default="", help="force question types independent of hops: factual,multi_hop,synthesis,creative or L1-L4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_URL, help="OpenAI-compatible API base URL (set QAG_LLM_BASE_URL)")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="generation model name (set QAG_LLM_MODEL)")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--dry-run", action="store_true", help="print paper selection plan without calling the LLM")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.source = SOURCE_ALIASES[args.source]
    generate(args)


if __name__ == "__main__":
    main()
