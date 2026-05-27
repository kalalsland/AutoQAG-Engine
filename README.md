# AutoQAG-Engine

**Automated Knowledge-Grounded Question Generation for domain-specific benchmarks.**

AutoQAG-Engine generates multi-hop KGQA (Knowledge Graph Question Answering) benchmark questions from your own document corpus — PDFs and/or a structured knowledge base — using an LLM generation step followed by a multi-layer local quality evaluation pipeline.

The engine was originally built for electromagnetic metamaterials / FSS research, but the architecture is **domain-agnostic**. Adapting it to a new field takes fewer than 20 lines of configuration changes (see [Adapting to a New Domain](#adapting-to-a-new-domain)).

---

## Features

- **Evidence-card grounding** — evidence is extracted and ranked before the LLM writes the question; every factual claim must cite an evidence-card ID
- **Multi-hop reasoning support** — configurable hop counts (L1 factual → L4 creative)
- **Three source modes** — internal KB only, external PDF only, or mixed KB+PDF
- **Four-layer quality evaluation** — structure self-check → local evidence/numeric/KP checks → reasoning-path validation → optional LLM-as-a-Judge
- **Domain-configurable** — swap domain keywords, intents, and question-type labels with no core code changes
- **Reproducible** — seeded random sampling, deterministic evaluation scripts, no external dependencies for local checks

---

## Directory Structure

```text
QAG/
├── generate_questions.py      # Entry point: generate questions
├── review_questions.py        # Entry point: review / evaluate questions
├── run_qag_pipeline.py        # Entry point: generate + review in one command
├── compare_question_sets.py   # Compare quality metrics across question sets
├── extern_data/               # Place your expert PDFs here (not committed)
├── intern_data/               # Optional: kb.db internal knowledge base (not committed)
├── output/                    # Generated question JSON files
│   ├── L1_*/                  # Factual (1-hop) questions
│   ├── L2_*/                  # Multi-hop (2-hop) questions
│   ├── L3_*/                  # Synthesis (3-hop) questions  ← one sample included
│   ├── L4_*/                  # Creative/expert (4-hop) questions  ← one sample included
│   └── reports/               # Evaluation reports (generated at runtime)
├── pipline/
│   ├── auto_generate_v3.py    # Core generation engine
│   ├── evaluation.py          # Evaluation orchestrator
│   └── export_to_excel.py     # Optional Excel export
└── script/
    ├── selfcheck_questions.py         # Layer 1: structure self-check
    ├── check_question_quality.py      # Layer 2: evidence/numeric/KP quality
    ├── validate_reasoning_paths.py    # Layer 3: reasoning-path validation
    ├── llm_judge_questions.py         # Layer 4: LLM-as-a-Judge (optional)
    └── export_final_questions.py      # Export final review artifact
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install openai pymupdf
# Optional: pip install openpyxl  (for Excel export)
```

### 2. Configure the LLM endpoint

```bash
export QAG_LLM_BASE_URL="https://api.openai.com/v1"   # any OpenAI-compatible endpoint
export QAG_API_KEY="sk-..."
export QAG_LLM_MODEL="gpt-4o"                          # generation model
```

### 3. Add your source documents

**Option A — External PDFs only** (no KB required):

```bash
cp your_papers/*.pdf QAG/extern_data/
```

**Option B — Internal knowledge base** (SQLite `kb.db`):

```bash
cp your_kb.db QAG/intern_data/kb.db
```

The KB must have tables `papers_metadata(paper_id, title, domains)` and `paper_chunks(paper_id, field_type, content)`.

**Option C — Mixed** (KB + PDFs): do both.

### 4. Generate questions

```bash
# Dry-run: see paper selection plan without calling the LLM
python QAG/generate_questions.py --source external --hops 1,2,3 --dry-run

# Generate questions (external PDFs, 2 questions per domain per hop)
python QAG/generate_questions.py --source external --hops 1,2,3 --num-per-domain 2

# Mixed mode with 3 papers per question
python QAG/generate_questions.py --source mixed --hops 2,3 --paper-range 2-3
```

### 5. Review questions

```bash
# Local checks only (no LLM needed)
python QAG/review_questions.py

# Add LLM-as-a-Judge (requires QAG_LLM_BASE_URL)
python QAG/review_questions.py --with-llm-judge --model gpt-4o

# Spot-check first 5 questions only
python QAG/review_questions.py --with-llm-judge --limit 5
```

### 6. Full pipeline

```bash
python QAG/run_qag_pipeline.py \
  --source mixed \
  --hops 1,2,3 \
  --num-per-domain 2 \
  --with-llm-judge
```

---

## Generation Parameters

| Parameter | Description | Example |
| --- | --- | --- |
| `--source` | Data source | `internal` / `external` / `mixed` |
| `--hops` | Hop lengths (comma-separated) | `1` / `2` / `1,2,3` |
| `--paper-range` | Papers per question | `1` / `2-3` / `auto` |
| `--domains` | Domain codes (comma-separated) | `FABS,HCFG,MECH,POPT` |
| `--num-per-domain` | Questions per domain per hop | `2` |
| `--question-types` | Override auto hop→type mapping | `L3` / `synthesis,creative` |
| `--intents` | Intent sequence (rotated) | `mechanism,optimization` |
| `--extern-dir` | PDF directory | default `QAG/extern_data` |
| `--kb-db` | KB path | optional |
| `--output-dir` | Output directory | default `QAG/output` |
| `--dry-run` | Plan without LLM | flag |
| `--seed` | Random seed for reproducibility | `42` |

### Question types

| Code | Alias | Hops | Description |
| --- | --- | --- | --- |
| L1 | `factual` | 1 | Single-source fact retrieval |
| L2 | `multi_hop` / `reasoning` | 2 | Multi-source chain reasoning |
| L3 | `synthesis` / `summary` | 3 | Cross-paper synthesis / trend |
| L4 | `creative` / `innovation` | ≥4 | Open-ended design with constraints |

By default `--hops` drives the question type automatically. Use `--question-types` to override.

---

## Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `QAG_LLM_BASE_URL` | OpenAI-compatible API base URL | *(required, no default)* |
| `QAG_LLM_MODEL` | Generation model name | `gpt-4o` |
| `QAG_API_KEY` | API key (also reads `OPENAI_API_KEY`) | `EMPTY` |
| `QAG_JUDGE_MODEL` | LLM judge model (if different) | `gpt-4o` |
| `QAG_KB_DB` | Explicit path to `kb.db` | auto-searched |
| `LKE_ROOT` | Root of an LKE-format project (for KB lookup) | auto-searched |

---

## Output Format

Each question is saved as a JSON file. Example schema:

```json
{
  "id": "DOMAIN-H2-001",
  "question": "...",
  "difficulty_level": "L2",
  "hop_count": 2,
  "question_type": "multi_hop",
  "domain": "MECH",
  "intent": "mechanism",
  "recommended_papers": ["Paper Title A", "Paper Title B"],
  "expected_path_nodes": [
    {"node": "concept A", "evidence_ids": ["EV-001"]},
    {"node": "concept B", "evidence_ids": ["EV-002"]},
    {"node": "conclusion", "evidence_ids": ["EV-001", "EV-002"]}
  ],
  "evidence_schema": [...],
  "reasoning_chain": [...],
  "gold_evidence": [
    {"evidence_id": "EV-001", "source_uid": "...", "source_kind": "external_pdf", "text": "..."}
  ],
  "ground_truth": {
    "answer": "...",
    "key_points": ["point 1", "point 2"]
  },
  "annotation_meta": {
    "source_mode": "mixed_kb_pdf",
    "model": "gpt-4o",
    "timestamp": "2026-01-01T00:00:00"
  }
}
```

See `output/L3_*/FABS-H3-037.json` and `output/L4_*/FABS-H4-041.json` for full examples.

---

## Evaluation Pipeline

The review pipeline runs four independent layers:

| Layer | Script | What it checks |
| --- | --- | --- |
| 1. Structure | `selfcheck_questions.py` | Required fields, hop/level consistency, KB reference hits |
| 2. Quality | `check_question_quality.py` | Evidence grounding (≥0.6), numeric hallucination, key-point style |
| 3. Reasoning | `validate_reasoning_paths.py` | Path-node support in source text, node count vs hop, mixed-source coverage |
| 4. LLM Judge | `llm_judge_questions.py` | 7 semantic dimensions via LLM (optional) |

Reports are written to `QAG/output/reports/`.

---

## Adapting to a New Domain

All domain-specific configuration is concentrated in **`QAG/pipline/auto_generate_v3.py`** (lines 69–145). No changes to the core pipeline are required.

### 1. Replace domain codes and names

```python
# In auto_generate_v3.py
DOMAIN_NAME = {
    "DOM1": "Your First Domain",
    "DOM2": "Your Second Domain",
}
DOMAINS = list(DOMAIN_NAME)
```

### 2. Replace domain classification keywords

These keywords are used to auto-classify PDFs (by filename/title) into domains:

```python
DOMAIN_CLASSIFY_KWS: dict[str, list[str]] = {
    "DOM1": ["keyword_a", "keyword_b", "..."],
    "DOM2": ["keyword_c", "keyword_d", "..."],
}
```

### 3. Replace topic filter keywords

Used to filter papers from the internal KB to those relevant to your benchmark:

```python
TOPIC_KWS = [
    "your main topic phrase",
    "alternative term",
]
```

### 4. Replace intents

```python
DEFAULT_INTENTS = [
    "mechanism",
    "design",
    "comparison",
    "application",
    "limitation",
]
```

### 5. Adjust the LLM prompt

The system and user prompts in `build_prompt()` (end of `auto_generate_v3.py`) contain a brief domain description. Replace the two lines that name the field:

```python
system = (
    "You write KGQA benchmark questions for <YOUR DOMAIN>. "
    "Return one compact valid JSON object only. Do not use markdown."
)
```

### 6. Update quality-check domain terms (optional)

In `script/check_question_quality.py`, `DOMAIN_TERMS` controls domain-specificity scoring. Update the list with representative terms from your field.

### 7. Run a dry-run to validate

```bash
python QAG/generate_questions.py \
  --source external \
  --domains DOM1,DOM2 \
  --hops 1,2 \
  --dry-run
```

---

## Customising the JSON Schema

The output schema is determined by the JSON template at the end of `build_prompt()` in `auto_generate_v3.py`. You can:

- **Add fields** to the JSON template and handle them in `assemble_question()`.
- **Remove optional fields** (e.g. `evidence_schema`, `reasoning_chain`) by removing them from the template.
- **Change `expected_key_relations`** vocabulary to match your domain ontology.

The evaluation scripts tolerate missing optional fields gracefully.

---

## Example Output

The repository includes two sample questions generated for the electromagnetic metamaterials domain:

- `output/L3_.../FABS-H3-037.json` — L3 synthesis question (mixed KB+PDF source)
- `output/L4_.../FABS-H4-041.json` — L4 creative question (external PDF only)

These demonstrate the full JSON structure including evidence cards, reasoning chain, and ground-truth key points.

---

## Requirements

| Package | Purpose | Required? |
| --- | --- | --- |
| `openai` | LLM generation & judge API | Yes (for generation / LLM judge) |
| `pymupdf` (fitz) | PDF text extraction | Yes (for external PDF mode) |
| `openpyxl` | Excel export | No |

```bash
pip install openai pymupdf
```

Python ≥ 3.10 required (uses `X | Y` union type syntax).

---

## License

MIT License — see `LICENSE` for details.

---

## Citation

If you use AutoQAG-Engine in your research, please cite:

```bibtex
@software{autoqag2026,
  title   = {AutoQAG-Engine: Automated Knowledge-Grounded Question Generation},
  year    = {2026},
  url     = {https://github.com/kalalsland/AutoQAG-Engine}
}
```
