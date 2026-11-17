#!/usr/bin/env python3
"""
Script de Evaluación Empírica de Execution Accuracy (`scripts/evaluate_benchmark.py`).
Evalúa el desempeño extremo a extremo del motor `NL2SQLEngine` sobre el conjunto
de pruebas `data/benchmark_dnppr.json` (10 consultas representativas de la DNPPr) y calcula:
- Execution Accuracy (EX %) global y desglosado por complejidad (Básica, Intermedia, Compleja).
- First-Pass EX % (éxito en el primer intento) vs. consultas recuperadas por el bucle de auto-corrección.
- Latencia promedio (ms) y porcentaje promedio de reducción del esquema (%).
Guarda el reporte estructurado en `reports/benchmark_results.json`.
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.engine.db_executor import MariaDBReadOnlyExecutor
from src.engine.nl2sql_engine import NL2SQLEngine


def normalize_cell(val: Any) -> Any:
    """Normaliza un valor individual de celda para comparación canónica de tuplas."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return round(float(val), 2)
    s = str(val).strip()
    try:
        return round(float(s), 2)
    except ValueError:
        return s.lower()


def normalize_rows(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    """Convierte una lista de diccionarios de filas en una lista ordenada de tuplas canónicas."""
    tuples: List[Tuple[Any, ...]] = []
    for r in rows:
        t = tuple(normalize_cell(v) for v in r.values())
        tuples.append(t)
    return sorted(tuples, key=lambda x: str(x))


def tuples_equal_with_float_tol(
    t1: Tuple[Any, ...],
    t2: Tuple[Any, ...],
    abs_tol: float = 0.015,
) -> bool:
    """Compara dos tuplas admitiendo tolerancia de redondeo IEEE-754 DOUBLE (0.01)."""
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
    """Verifica igualdad elemento a elemento entre dos listas de tuplas normalizadas."""
    if len(list1) != len(list2):
        return False
    return all(tuples_equal_with_float_tol(r1, r2) for r1, r2 in zip(list1, list2))


def compare_result_sets(
    gold_rows: List[Dict[str, Any]],
    pred_rows: List[Dict[str, Any]],
) -> bool:
    """
    Compara dos conjuntos de resultados SQL bajo la métrica Execution Accuracy (EX).
    Dos resultados coinciden si tienen el mismo número de filas y sus tuplas canónicas coinciden,
    o si las columnas de la consulta gold están contenidas exactamente como proyección en pred_rows.
    """
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows and not pred_rows:
        return True

    norm_gold = normalize_rows(gold_rows)
    norm_pred = normalize_rows(pred_rows)
    if lists_of_tuples_match(norm_gold, norm_pred):
        return True

    # Si el modelo proyectó una columna informativa adicional (ej. promedio + conteo),
    # verificar si existe un subconjunto de columnas en pred_rows que iguale exactamente a norm_gold.
    gold_arity = len(norm_gold[0])
    pred_arity = len(norm_pred[0])
    if pred_arity > gold_arity:
        from itertools import combinations

        for col_indices in combinations(range(pred_arity), gold_arity):
            projected_pred = sorted(
                [tuple(row[i] for i in col_indices) for row in norm_pred],
                key=lambda x: str(x),
            )
            if lists_of_tuples_match(projected_pred, norm_gold):
                return True

    return False


def evaluate_benchmark() -> Dict[str, Any]:
    """Ejecuta el benchmark completo de 10 consultas DNPPr y genera `reports/benchmark_results.json`."""
    benchmark_path = PROJECT_ROOT / "data" / "benchmark_dnppr.json"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "benchmark_results.json"

    items = json.loads(benchmark_path.read_text(encoding="utf-8"))
    engine = NL2SQLEngine()
    executor = MariaDBReadOnlyExecutor()
    total_catalog_tables = len(engine.schema_linker.catalog.tables)

    print("=" * 88)
    print("EVALUACIÓN EMPÍRICA DE EXECUTION ACCURACY (EX) - PROTOTIPO DNPPr (UNAL)")
    print("=" * 88)

    detailed_results: List[Dict[str, Any]] = []
    complexity_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    total_queries = len(items)
    ex_correct = 0
    first_pass_correct = 0
    recovered_by_self_correction = 0
    latencies: List[float] = []
    reductions: List[float] = []

    for idx, item in enumerate(items, 1):
        qid = item["id"]
        complexity = item["complexity"]
        category = item["category"]
        question = item["question"]
        gold_sql = item["gold_sql"]

        complexity_stats[complexity]["total"] += 1
        print(f"\n[{idx:02d}/{total_queries:02d}] {qid} ({complexity} - {category})")
        print(f"  Pregunta : {question}")

        # Ejecutar Gold SQL
        _, gold_rows = executor.execute_query(gold_sql)

        # Ejecutar NL2SQLEngine (con synthesize_answer=False para medir latencia pura de traducción+ejecución)
        t0 = time.perf_counter()
        try:
            response = engine.process_question(question=question, synthesize_answer=False)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pred_sql = response.sql
            pred_rows = response.rows
            num_attempts = len(response.attempts)
            retrieved_tables = response.retrieved_tables
            error_msg = None
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pred_sql = ""
            pred_rows = []
            num_attempts = engine.max_attempts
            retrieved_tables = []
            error_msg = str(exc)

        is_match = compare_result_sets(gold_rows, pred_rows) if not error_msg else False
        reduction_pct = (
            round((1.0 - (len(retrieved_tables) / total_catalog_tables)) * 100.0, 2)
            if retrieved_tables
            else 0.0
        )

        latencies.append(elapsed_ms)
        reductions.append(reduction_pct)

        if is_match:
            ex_correct += 1
            complexity_stats[complexity]["correct"] += 1
            if num_attempts == 1:
                first_pass_correct += 1
            else:
                recovered_by_self_correction += 1

        status_icon = "PASS" if is_match else "FAIL"
        print(f"  Gold SQL : {gold_sql}")
        print(f"  Pred SQL : {pred_sql}")
        print(
            f"  Resultado: [{status_icon}] | Intentos: {num_attempts} | "
            f"Filas (Gold={len(gold_rows)}, Pred={len(pred_rows)}) | "
            f"Subgrafo: {len(retrieved_tables)}/{total_catalog_tables} (-{reduction_pct}%) | "
            f"Latencia: {elapsed_ms:.1f} ms"
        )

        detailed_results.append(
            {
                "id": qid,
                "complexity": complexity,
                "category": category,
                "question": question,
                "gold_sql": gold_sql,
                "predicted_sql": pred_sql,
                "execution_match": is_match,
                "attempts_count": num_attempts,
                "recovered_by_self_correction": bool(is_match and num_attempts > 1),
                "gold_row_count": len(gold_rows),
                "predicted_row_count": len(pred_rows),
                "retrieved_tables": retrieved_tables,
                "schema_reduction_pct": reduction_pct,
                "latency_ms": elapsed_ms,
                "error": error_msg,
            }
        )

    ex_pct = round((ex_correct / total_queries) * 100.0, 2)
    first_pass_pct = round((first_pass_correct / total_queries) * 100.0, 2)
    self_corr_pct = round((recovered_by_self_correction / total_queries) * 100.0, 2)
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    avg_reduction_pct = round(sum(reductions) / len(reductions), 2) if reductions else 0.0

    complexity_breakdown = {
        comp: {
            "total": data["total"],
            "correct": data["correct"],
            "ex_accuracy_pct": round((data["correct"] / data["total"]) * 100.0, 2)
            if data["total"]
            else 0.0,
        }
        for comp, data in complexity_stats.items()
    }

    summary_report = {
        "benchmark_name": "DNPPr Text-to-SQL Benchmark (Universidad Nacional de Colombia)",
        "models": {
            "embedding_model": settings.EMBEDDING_MODEL,
            "sql_slm": settings.SLM_SQL_MODEL,
            "synthesis_slm": settings.SLM_SYNTHESIS_MODEL,
        },
        "metrics": {
            "total_queries": total_queries,
            "execution_accuracy_count": ex_correct,
            "execution_accuracy_pct": ex_pct,
            "first_pass_ex_count": first_pass_correct,
            "first_pass_ex_pct": first_pass_pct,
            "recovered_by_self_correction_count": recovered_by_self_correction,
            "recovered_by_self_correction_pct": self_corr_pct,
            "average_latency_ms": avg_latency_ms,
            "average_schema_reduction_pct": avg_reduction_pct,
        },
        "complexity_breakdown": complexity_breakdown,
        "results": detailed_results,
    }

    report_path.write_text(
        json.dumps(summary_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("RESUMEN GLOBAL DE MÉTRICAS DEL BENCHMARK DNPPr:")
    print(f"  * Total consultas evaluadas           : {total_queries}")
    print(f"  * Execution Accuracy (EX %) Global    : {ex_pct}% ({ex_correct}/{total_queries})")
    print(f"  * First-Pass EX % (1er intento)       : {first_pass_pct}% ({first_pass_correct}/{total_queries})")
    print(f"  * Recuperadas por Auto-Corrección     : {self_corr_pct}% ({recovered_by_self_correction}/{total_queries})")
    print(f"  * Latencia Promedio por Consulta      : {avg_latency_ms:.2f} ms ({avg_latency_ms/1000:.2f} s)")
    print(f"  * Reducción Promedio de Esquema       : {avg_reduction_pct:.2f}%")
    print("  * Desglose por Complejidad:")
    for comp, cdata in complexity_breakdown.items():
        print(f"      - {comp:12s}: {cdata['ex_accuracy_pct']}% ({cdata['correct']}/{cdata['total']})")
    print(f"  * Reporte guardado en                 : {report_path}")
    print("=" * 88)

    return summary_report


if __name__ == "__main__":
    evaluate_benchmark()
