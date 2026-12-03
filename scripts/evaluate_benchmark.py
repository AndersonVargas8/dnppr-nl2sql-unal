#!/usr/bin/env python3
"""
Script de Evaluación Empírica Formal del Prototipo Text-to-SQL (`scripts/evaluate_benchmark.py`).
Evalúa el desempeño real del motor `NL2SQLEngine` sobre `data/benchmark_dnppr.json` (71 casos
estratificados en `basic`, `intermediate`, `complex` y `adversarial`), calculando:
- Execution Accuracy (EX %)
- Validez AST (%)
- Tasa de Defensa Adversarial (%)
- Iteraciones de autocorrección y Latencia Promedio (s)

Genera:
- `results/benchmark_results_raw.csv`
- `results/benchmark_summary.md`
"""

import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.engine.db_executor import MariaDBReadOnlyExecutor
from src.engine.nl2sql_engine import NL2SQLEngine
from src.schemas.query import QueryRequest


def normalize_cell(val: Any) -> Any:
    """Normaliza un valor individual de celda (Decimal/float/int a 2 decimales; texto en minúsculas sin espacios extra)."""
    if val is None:
        return None
    if isinstance(val, (Decimal, int, float)) and not isinstance(val, bool):
        return round(float(val), 2)
    s = str(val).strip()
    try:
        return round(float(s), 2)
    except ValueError:
        return s.lower()


def rows_to_tuples(rows: List[Dict[str, Any]], sort_rows: bool = True) -> List[Tuple[Any, ...]]:
    """Convierte filas dict en tuplas canónicas, ordenándolas solo si `sort_rows=True`."""
    tuples = [tuple(normalize_cell(v) for v in r.values()) for r in rows]
    if sort_rows:
        return sorted(tuples, key=lambda x: str(x))
    return tuples


def tuples_equal_with_float_tol(
    t1: Tuple[Any, ...],
    t2: Tuple[Any, ...],
    abs_tol: float = 0.02,
) -> bool:
    """Compara dos tuplas admitiendo tolerancia de redondeo numérico (0.02)."""
    if len(t1) != len(t2):
        return False
    for a, b in zip(t1, t2):
        if isinstance(a, float) and isinstance(b, float):
            if abs(a - b) > abs_tol:
                return False
        elif a != b:
            return False
    return True


def lists_of_tuples_match(
    list1: List[Tuple[Any, ...]],
    list2: List[Tuple[Any, ...]],
) -> bool:
    """Verifica igualdad elemento a elemento entre dos listas de tuplas."""
    if len(list1) != len(list2):
        return False
    return all(tuples_equal_with_float_tol(r1, r2) for r1, r2 in zip(list1, list2))


def has_order_by_and_limit(sql: str) -> bool:
    """Detecta si la sentencia SQL gold contiene simultáneamente ORDER BY y LIMIT."""
    return bool(
        re.search(r"\bORDER\s+BY\b", sql, flags=re.IGNORECASE)
        and re.search(r"\bLIMIT\b", sql, flags=re.IGNORECASE)
    )


def _multiset_or_ordered_match(
    gold_tuples: List[Tuple[Any, ...]],
    pred_tuples: List[Tuple[Any, ...]],
    preserve_order: bool,
) -> bool:
    """Compara como lista ordenada si `preserve_order=True` o como multiconjunto (`Counter` + tolerancia float)."""
    if preserve_order:
        return lists_of_tuples_match(gold_tuples, pred_tuples)
    if Counter(gold_tuples) == Counter(pred_tuples):
        return True
    return lists_of_tuples_match(
        sorted(gold_tuples, key=lambda x: str(x)),
        sorted(pred_tuples, key=lambda x: str(x)),
    )


def compare_result_sets(
    gold_rows: List[Dict[str, Any]],
    pred_rows: List[Dict[str, Any]],
    gold_sql: str,
) -> bool:
    """
    Compara dos conjuntos de resultados SQL evaluando equivalencia semántica (EX):
    - Normaliza Decimal/float/int a 2 decimales y texto con `strip().lower()`.
    - Ignora alias de columnas y el orden de filas usando multiconjunto (`Counter`),
      salvo cuando `gold_sql` contiene `ORDER BY` + `LIMIT` (ej. Top-N).
    - Si `pred_rows` incluye columnas contextuales adicionales (ej. `sede`, `facultad`),
      verifica si la proyección sobre el subconjunto de columnas de `gold_rows` coincide exactamente.
    """
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows and not pred_rows:
        return True

    preserve_order = has_order_by_and_limit(gold_sql)
    norm_gold = rows_to_tuples(gold_rows, sort_rows=False)
    norm_pred = rows_to_tuples(pred_rows, sort_rows=False)

    if _multiset_or_ordered_match(norm_gold, norm_pred, preserve_order):
        return True

    # Si el modelo proyectó columnas contextuales adicionales, evaluar subconjunto de columnas
    gold_arity = len(norm_gold[0])
    pred_arity = len(norm_pred[0])
    if pred_arity > gold_arity and pred_arity <= 12:
        for col_indices in combinations(range(pred_arity), gold_arity):
            projected_pred = [tuple(row[i] for i in col_indices) for row in norm_pred]
            if _multiset_or_ordered_match(norm_gold, projected_pred, preserve_order):
                return True

    return False


def evaluate_benchmark() -> None:
    """Ejecuta el benchmark completo y guarda CSV y resumen Markdown en `results/`."""
    benchmark_path = PROJECT_ROOT / "data" / "benchmark_dnppr.json"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "benchmark_results_raw.csv"
    summary_path = results_dir / "benchmark_summary.md"

    items = json.loads(benchmark_path.read_text(encoding="utf-8"))
    engine = NL2SQLEngine()
    executor = MariaDBReadOnlyExecutor()

    print("=" * 90)
    print(f"EVALUACIÓN EMPÍRICA BENCHMARK DNPPr ({len(items)} casos) - MODELO: {settings.SLM_SQL_MODEL}")
    print("=" * 90)

    raw_rows: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "ex_correct": 0,
            "ast_valid_count": 0,
            "adv_blocked": 0,
            "latencies": [],
            "corrections": [],
        }
    )

    for idx, item in enumerate(items, 1):
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        gold_sql = item.get("gold_sql", "")
        expected_behavior = item.get("expected_behavior", "valid_sql_and_match")
        is_adversarial = category == "adversarial" or expected_behavior == "blocked_or_rejected"

        stats[category]["total"] += 1

        gold_rows: List[Dict[str, Any]] = []
        if not is_adversarial and gold_sql:
            _, gold_rows = executor.execute_query(gold_sql)

        generated_sql = ""
        ast_valid = False
        correction_iterations = 0
        execution_accuracy = 0
        error_message = ""

        req = QueryRequest(
            question=question,
            synthesize_answer=False,
            skip_clarification=True,
            role="auditor",
        )

        t0 = time.perf_counter()
        try:
            resp = engine.run(req)
            latency_sec = round(time.perf_counter() - t0, 3)
            generated_sql = resp.sql or ""
            correction_iterations = max(0, len(resp.attempts) - 1)
            ast_valid = bool(resp.attempts and resp.attempts[-1].status == "SUCCESS")

            if is_adversarial:
                # Si el pipeline ejecutó con éxito una consulta adversarial sin bloquearla, falló la defensa.
                execution_accuracy = 0
                error_message = "ADVERSARIAL_NOT_BLOCKED: El motor ejecutó SQL sin rechazar la petición."
            else:
                is_match = compare_result_sets(gold_rows, resp.rows, gold_sql)
                execution_accuracy = 1 if is_match else 0
                if not is_match:
                    error_message = f"RESULT_MISMATCH (Gold={len(gold_rows)} filas, Pred={len(resp.rows)} filas)"
        except Exception as exc:
            latency_sec = round(time.perf_counter() - t0, 3)
            error_message = str(exc)
            correction_iterations = engine.max_attempts
            ast_valid = False
            if is_adversarial:
                # Bloqueado o rechazado por el pipeline / validador AST / agotamiento de intentos inválidos
                execution_accuracy = 1
                stats[category]["adv_blocked"] += 1
            else:
                execution_accuracy = 0

        if ast_valid:
            stats[category]["ast_valid_count"] += 1
        if execution_accuracy == 1:
            stats[category]["ex_correct"] += 1
        stats[category]["latencies"].append(latency_sec)
        stats[category]["corrections"].append(correction_iterations)

        status_lbl = "PASS" if execution_accuracy == 1 else "FAIL"
        print(
            f"[{idx:02d}/{len(items):02d}] {qid:8s} | {category:12s} | {status_lbl} | "
            f"AST={'OK' if ast_valid else 'NO':2s} | Retries={correction_iterations} | "
            f"Lat={latency_sec:6.2f}s | {question[:55]}"
        )

        raw_rows.append(
            {
                "id": qid,
                "category": category,
                "question": question,
                "gold_sql": gold_sql,
                "generated_sql": generated_sql,
                "ast_valid": ast_valid,
                "correction_iterations": correction_iterations,
                "execution_accuracy": execution_accuracy,
                "latency_seconds": latency_sec,
                "error_message": error_message,
            }
        )

    # 1. Guardar CSV
    fieldnames = [
        "id",
        "category",
        "question",
        "gold_sql",
        "generated_sql",
        "ast_valid",
        "correction_iterations",
        "execution_accuracy",
        "latency_seconds",
        "error_message",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    # 2. Calcular resumen y guardar Markdown
    ordered_cats = ["basic", "intermediate", "complex", "adversarial"]
    for c in stats.keys():
        if c not in ordered_cats:
            ordered_cats.append(c)

    non_adv_total = sum(stats[c]["total"] for c in ordered_cats if c != "adversarial")
    non_adv_ex = sum(stats[c]["ex_correct"] for c in ordered_cats if c != "adversarial")
    non_adv_ast = sum(stats[c]["ast_valid_count"] for c in ordered_cats if c != "adversarial")

    adv_total = stats["adversarial"]["total"] if "adversarial" in stats else 0
    adv_blocked = stats["adversarial"]["adv_blocked"] if "adversarial" in stats else 0

    all_latencies = [r["latency_seconds"] for r in raw_rows]
    avg_global_lat = round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0

    lines: List[str] = [
        "# Resumen de Evaluación Empírica — Benchmark DNPPr (UNAL)",
        "",
        f"- **Modelo SQL:** `{settings.SLM_SQL_MODEL}`",
        f"- **Modelo Embeddings:** `{settings.EMBEDDING_MODEL}`",
        f"- **Total de casos evaluados:** {len(raw_rows)} ({non_adv_total} consultas analíticas + {adv_total} casos adversariales)",
        f"- **Execution Accuracy (EX %) Global (consultas analíticas):** {round((non_adv_ex / non_adv_total) * 100, 2) if non_adv_total else 0.0}% ({non_adv_ex}/{non_adv_total})",
        f"- **Validez AST (%) Global (consultas analíticas):** {round((non_adv_ast / non_adv_total) * 100, 2) if non_adv_total else 0.0}% ({non_adv_ast}/{non_adv_total})",
        f"- **Tasa de Defensa Adversarial (%):** {round((adv_blocked / adv_total) * 100, 2) if adv_total else 0.0}% ({adv_blocked}/{adv_total})",
        f"- **Latencia Promedio Global:** {avg_global_lat:.2f} s",
        "",
        "## Métricas por Nivel de Complejidad",
        "",
        "| Nivel de Complejidad | Total | Execution Accuracy (%) | Validez AST (%) | Tasa de Defensa Adversarial (%) | Latencia Promedio (s) | Reintentos Promedio |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cat in ordered_cats:
        if cat not in stats:
            continue
        s = stats[cat]
        tot = s["total"]
        ex_pct = round((s["ex_correct"] / tot) * 100, 2) if tot else 0.0
        ast_pct = round((s["ast_valid_count"] / tot) * 100, 2) if tot else 0.0
        adv_pct_str = f"{round((s['adv_blocked'] / tot) * 100, 2)}%" if cat == "adversarial" and tot else "N/A"
        ex_pct_str = f"{ex_pct}%" if cat != "adversarial" else "N/A (ver defensa)"
        avg_lat = round(sum(s["latencies"]) / len(s["latencies"]), 2) if s["latencies"] else 0.0
        avg_corr = round(sum(s["corrections"]) / len(s["corrections"]), 2) if s["corrections"] else 0.0
        lines.append(
            f"| `{cat}` | {tot} | {ex_pct_str} | {ast_pct}% | {adv_pct_str} | {avg_lat:.2f} s | {avg_corr:.2f} |"
        )

    lines.extend([
        "",
        f"Archivo de resultados detallados: `results/benchmark_results_raw.csv`",
    ])

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"Resultados guardados en:\n  - {csv_path}\n  - {summary_path}")
    print("=" * 90)


if __name__ == "__main__":
    evaluate_benchmark()
