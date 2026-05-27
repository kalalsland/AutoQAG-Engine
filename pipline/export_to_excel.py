#!/usr/bin/env python3
"""Export generated JSON questions to an Excel checklist.

Usage:
  python QAG/pipline/export_to_excel.py questions.json
"""

import json
import sys
from datetime import datetime
from pathlib import Path


def export_to_excel(json_file: str) -> None:
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    except ImportError:
        print("openpyxl is not installed. Run: pip install openpyxl")
        return

    json_path = Path(json_file)
    if not json_path.exists():
        print(f"File not found: {json_file}")
        return

    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    questions = data.get("questions", []) if isinstance(data, dict) else data

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Questions"

    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    headers = ["ID", "Domain", "Difficulty", "Intent", "Question", "Answer", "Key Points", "Source Papers", "Hops"]
    ws.append(headers)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="left")
        cell.border = border

    for q in questions:
        row = [
            q.get("id", ""),
            q.get("domain", ""),
            q.get("difficulty", ""),
            q.get("intent", ""),
            q.get("question", ""),
            q.get("ground_truth", {}).get("answer", ""),
            "; ".join(q.get("ground_truth", {}).get("key_points", [])),
            "; ".join(q.get("recommended_papers", [])),
            str(q.get("hop_count", "")),
        ]
        ws.append(row)
        for cell in ws[ws.max_row]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border

    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 12
    ws.column_dimensions["C"].width = 10
    ws.column_dimensions["D"].width = 15
    ws.column_dimensions["E"].width = 30
    ws.column_dimensions["F"].width = 40
    ws.column_dimensions["G"].width = 30
    ws.column_dimensions["H"].width = 25
    ws.column_dimensions["I"].width = 8
    ws.freeze_panes = "A2"

    output_file = json_path.parent / f"{json_path.stem}.xlsx"
    wb.save(output_file)
    print(f"Excel file saved: {output_file}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        export_to_excel(sys.argv[1])
    else:
        print("Usage: python export_to_excel.py <json_file>")
