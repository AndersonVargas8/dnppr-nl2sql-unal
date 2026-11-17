#!/usr/bin/env python3
"""
Pipeline utilitario de carga masiva de datos semilla (Seeds) para MariaDB.
Proyecto TFM - Dirección Nacional de Programas Curriculares de Pregrado (DNPPr)
Universidad Nacional de Colombia.

Características:
- Lee credenciales desde `.env` y conecta mediante `pymysql`.
- Ordena los archivos `.sql` en orden topológico de dependencias relacionales.
- Desactiva `FOREIGN_KEY_CHECKS=0` y `UNIQUE_CHECKS=0` durante la carga masiva y
  los restaura garantizadamente al finalizar.
- Filtra automáticamente atributos PII prohibidos (Privacy-by-Design) si algún
  archivo `.sql` externo los incluyera en su encabezado `INSERT INTO`.
- Procesa archivos masivos (ej. >500 MB) por streaming en lotes (batches) para
  evitar desbordamiento de memoria o errores `Packet too large`.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

import pymysql
from dotenv import load_dotenv

FORBIDDEN_PII_COLUMNS: Set[str] = {
    "documento",
    "documento_inicial",
    "nombres",
    "apellido1",
    "apellido2",
    "correo_institucional",
    "correo_personal",
    "telefono",
    "dni_director",
    "dni_codirector",
}

TOPOLOGICAL_ORDER: List[str] = [
    "sede",
    "nivel",
    "genero",
    "tipo_documento",
    "estado_academico",
    "tipo_acceso",
    "tipo_subacceso",
    "tipo_bloqueo",
    "tipo_desbloqueo",
    "tipo_estado_academico",
    "facultad",
    "uab",
    "programa",
    "plan",
    "asignatura",
    "tipologia_linea_acta",
    "acceso",
    "subacceso",
    "persona",
    "historia_academica",
    "admision",
    "matricula",
    "linea_acta",
    "bloqueo",
    "egreso",
    "trayectoria_academica",
]


def split_sql_tuple_fields(tuple_str: str) -> List[str]:
    """Divide los valores de una tupla SQL `(v1, v2, ...)` respetando comillas y escapes."""
    s = tuple_str.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    fields: List[str] = []
    curr: List[str] = []
    in_quote = False
    escape = False
    for ch in s:
        if escape:
            curr.append(ch)
            escape = False
            continue
        if ch == "\\":
            curr.append(ch)
            escape = True
            continue
        if ch == "'":
            in_quote = not in_quote
            curr.append(ch)
            continue
        if ch == "," and not in_quote:
            fields.append("".join(curr).strip())
            curr = []
        else:
            curr.append(ch)
    fields.append("".join(curr).strip())
    return fields


def filter_tuple_pii(row_line: str, keep_indices: List[int]) -> str:
    """Elimina las posiciones de columnas PII de una tupla SQL `(v1, v2, ...)`."""
    clean = row_line.strip().rstrip(",").rstrip(";")
    fields = split_sql_tuple_fields(clean)
    kept = [fields[i] for i in keep_indices if i < len(fields)]
    return "(" + ", ".join(kept) + ")"


def parse_insert_header(header_line: str) -> Optional[Tuple[str, List[str], Optional[str]]]:
    """
    Extrae (table_name, columns, first_tuple_if_any) de una línea `INSERT INTO ...`.
    Soporta tanto `values (v1, ...)` en la misma línea como en la siguiente.
    """
    m = re.match(
        r"^\s*insert\s+into\s+(?:`?\w+`?\.)?`?(\w+)`?\s*\(([^)]+)\)\s*(?:values\s*(.*))?$",
        header_line.strip(),
        re.IGNORECASE,
    )
    if not m:
        return None
    table_name = m.group(1)
    cols = [c.strip().strip("`") for c in m.group(2).split(",")]
    rest = m.group(3).strip() if m.group(3) else None
    return table_name, cols, rest


def load_sql_file_streaming(
    conn: pymysql.connections.Connection,
    sql_path: Path,
    batch_size: int = 2500,
) -> int:
    """Carga un archivo `.sql` en streaming por lotes, filtrando columnas PII si existen."""
    inserted_rows = 0
    table_name: Optional[str] = None
    kept_cols: List[str] = []
    keep_indices: List[int] = []
    has_pii = False
    batch: List[str] = []

    def flush_batch(cur) -> int:
        nonlocal batch
        if not batch or not table_name:
            return 0
        cols_sql = ", ".join(f"`{c}`" for c in kept_cols)
        values_sql = ",\n".join(batch)
        stmt = f"INSERT IGNORE INTO `{table_name}` ({cols_sql}) VALUES\n{values_sql};"
        cur.execute(stmt)
        count = len(batch)
        batch = []
        return count

    with conn.cursor() as cur, open(sql_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("--") or line.startswith("/*"):
                continue

            if line.lower().startswith("insert into"):
                if batch:
                    inserted_rows += flush_batch(cur)
                    conn.commit()
                parsed = parse_insert_header(line)
                if not parsed:
                    continue
                table_name, all_cols, rest = parsed
                keep_indices = [
                    i for i, c in enumerate(all_cols) if c.lower() not in FORBIDDEN_PII_COLUMNS
                ]
                kept_cols = [all_cols[i] for i in keep_indices]
                has_pii = len(kept_cols) != len(all_cols)
                if has_pii:
                    removed = [c for c in all_cols if c.lower() in FORBIDDEN_PII_COLUMNS]
                    print(f"  [Privacy-by-Design] Omitiendo columnas PII en {table_name}: {removed}")

                if rest:
                    tuple_str = rest.rstrip(",").rstrip(";").strip()
                    if tuple_str.startswith("("):
                        if has_pii:
                            tuple_str = filter_tuple_pii(tuple_str, keep_indices)
                        batch.append(tuple_str)
                continue

            if line.lower().startswith("values"):
                rest = re.sub(r"^values\s*", "", line, flags=re.IGNORECASE).strip()
                tuple_str = rest.rstrip(",").rstrip(";").strip()
                if tuple_str.startswith("("):
                    if has_pii:
                        tuple_str = filter_tuple_pii(tuple_str, keep_indices)
                    batch.append(tuple_str)
            elif line.startswith("("):
                tuple_str = line.rstrip(",").rstrip(";").strip()
                if has_pii:
                    tuple_str = filter_tuple_pii(tuple_str, keep_indices)
                batch.append(tuple_str)

            if len(batch) >= batch_size:
                inserted_rows += flush_batch(cur)
                conn.commit()

        if batch:
            inserted_rows += flush_batch(cur)
            conn.commit()

    return inserted_rows


def get_ordered_sql_files(seeds_dir: Path, only_tables: Optional[List[str]] = None) -> List[Path]:
    """Ordena los archivos `.sql` de `seeds_dir` según `TOPOLOGICAL_ORDER`."""
    all_files = {p.stem: p for p in sorted(seeds_dir.glob("*.sql"))}
    ordered: List[Path] = []
    seen: Set[str] = set()

    for tname in TOPOLOGICAL_ORDER:
        if tname in all_files:
            if not only_tables or tname in only_tables:
                ordered.append(all_files[tname])
            seen.add(tname)

    for stem, p in sorted(all_files.items()):
        if stem not in seen:
            if not only_tables or stem in only_tables:
                ordered.append(p)

    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cargador ordenado de semillas SQL para evaluacion_institucional_unal."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default="database/seeds",
        help="Directorio que contiene los archivos .sql a cargar (default: database/seeds).",
    )
    parser.add_argument(
        "--tables",
        nargs="*",
        help="Lista opcional de tablas específicas a cargar (ej. --tables persona admision).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2500,
        help="Número de registros por lote INSERT (default: 2500).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    db_host = os.getenv("DB_HOST", "127.0.0.1")
    db_port = int(os.getenv("DB_PORT", "3307"))
    db_name = os.getenv("MYSQL_DATABASE", "evaluacion_institucional_unal")
    db_user = "root"
    db_pass = os.getenv("MYSQL_ROOT_PASSWORD", "dnppr_root_secret_2026")

    seeds_dir = (project_root / args.dir).resolve()
    if not seeds_dir.exists():
        print(f"Error: El directorio {seeds_dir} no existe.", file=sys.stderr)
        sys.exit(1)

    sql_files = get_ordered_sql_files(seeds_dir, args.tables)
    if not sql_files:
        print(f"No se encontraron archivos .sql para cargar en {seeds_dir}.")
        return

    print(f"Conectando a MariaDB en {db_host}:{db_port}/{db_name}...")
    conn = pymysql.connect(
        host=db_host,
        port=db_port,
        user=db_user,
        password=db_pass,
        database=db_name,
        charset="utf8mb4",
        autocommit=False,
    )

    try:
        with conn.cursor() as cur:
            cur.execute("SET FOREIGN_KEY_CHECKS = 0;")
            cur.execute("SET UNIQUE_CHECKS = 0;")
        conn.commit()

        for sql_file in sql_files:
            t0 = time.time()
            size_mb = sql_file.stat().st_size / (1024 * 1024)
            print(f"-> Cargando `{sql_file.name}` ({size_mb:.2f} MB)...")
            rows = load_sql_file_streaming(conn, sql_file, batch_size=args.batch_size)
            elapsed = time.time() - t0
            print(f"   Completado: {rows:,} filas procesadas en {elapsed:.2f}s.")

    finally:
        with conn.cursor() as cur:
            cur.execute("SET UNIQUE_CHECKS = 1;")
            cur.execute("SET FOREIGN_KEY_CHECKS = 1;")
        conn.commit()
        conn.close()
        print("Checks de integridad restaurados (FOREIGN_KEY_CHECKS=1, UNIQUE_CHECKS=1).")


if __name__ == "__main__":
    main()
