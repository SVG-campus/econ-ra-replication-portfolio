#!/usr/bin/env python3
"""
PROJECT C STARTER (Melissa Dell 2025 JEL — Historical Document OCR / Extraction Audit):
Computes Cell-Level Exact Accuracy and Character Error Rate (CER) vs human-audited gold JSON.
"""

import json
from typing import Dict, List


def char_edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def audit_table_extraction(gold_rows: List[Dict[str, str]], pred_rows: List[Dict[str, str]]) -> Dict[str, float]:
    n = min(len(gold_rows), len(pred_rows))
    exact_hits, total_cells, total_chars, edit_sum = 0, 0, 0, 0
    for i in range(n):
        for k, gv in gold_rows[i].items():
            pv = str(pred_rows[i].get(k, "")).strip()
            gv_s = str(gv).strip()
            total_cells += 1
            total_chars += max(1, len(gv_s))
            edit_sum += char_edit_distance(gv_s, pv)
            if gv_s == pv:
                exact_hits += 1
    return {
        "n_rows_audited": n,
        "total_cells": total_cells,
        "exact_cell_accuracy": round(exact_hits / max(1, total_cells), 4),
        "cer": round(edit_sum / max(1, total_chars), 4),
    }


if __name__ == "__main__":
    gold = [{"state": "New York", "year": "1968", "min_wage": "1.60"}, {"state": "Maine", "year": "1968", "min_wage": "1.40"}]
    pred = [{"state": "New York", "year": "1968", "min_wage": "1.60"}, {"state": "Maine", "year": "1968", "min_wage": "1.4O"}]
    print(json.dumps(audit_table_extraction(gold, pred), indent=2))
