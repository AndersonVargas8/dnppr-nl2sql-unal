"""
Interceptor Determinista y Validador Estático AST mediante SQLGlot (`src/engine/sql_validator.py`).
Implementa los requisitos RF-05, RF-06 y RNF-05 del diseño arquitectónico de la DNPPr:
1. Limpieza de bloques Markdown producidos por el SLM.
2. Bloqueo estricto de mutaciones y sentencias múltiples (exclusivo SELECT / UNION).
3. Verificación contra el catálogo institucional (`SchemaCatalog`) y lista negra PII.
4. Inyección automática de protección de cardinalidad (`LIMIT 500`).
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src.core.config import settings
from src.schemas.metadata import SchemaCatalog, TableMetadata
from src.schemas.query import ValidationResult


class ASTSQLValidator:
    """
    Validador estático determinista basado en el Árbol de Sintaxis Abstracta (AST) de SQLGlot
    para el dialecto MariaDB/MySQL.
    """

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

    FORBIDDEN_AST_TYPES: Tuple[type, ...] = tuple(
        cls
        for cls in (
            getattr(exp, "Insert", None),
            getattr(exp, "Update", None),
            getattr(exp, "Delete", None),
            getattr(exp, "Drop", None),
            getattr(exp, "Alter", None),
            getattr(exp, "TruncateTable", None),
            getattr(exp, "Create", None),
            getattr(exp, "Grant", None),
            getattr(exp, "Revoke", None),
            getattr(exp, "Command", None),
            getattr(exp, "Into", None),
            getattr(exp, "LoadData", None),
            getattr(exp, "Set", None),
            getattr(exp, "Transaction", None),
            getattr(exp, "Commit", None),
            getattr(exp, "Rollback", None),
        )
        if cls is not None
    )

    AGGREGATE_NODE_TYPES: Tuple[type, ...] = tuple(
        cls
        for cls in (
            getattr(exp, "Count", None),
            getattr(exp, "Avg", None),
            getattr(exp, "Sum", None),
            getattr(exp, "Min", None),
            getattr(exp, "Max", None),
            getattr(exp, "GroupConcat", None),
        )
        if cls is not None
    )

    def __init__(
        self,
        catalog_path: Path = settings.METADATA_SCHEMA_PATH,
        default_limit: int = 500,
    ) -> None:
        self.catalog: SchemaCatalog = SchemaCatalog.from_json_file(catalog_path)
        self.table_map: Dict[str, TableMetadata] = {
            t.table_name.lower(): t for t in self.catalog.tables
        }
        self.table_columns_map: Dict[str, Set[str]] = {
            t.table_name.lower(): {c.name.lower() for c in t.columns}
            for t in self.catalog.tables
        }
        self.all_valid_columns: Set[str] = {
            c.name.lower() for t in self.catalog.tables for c in t.columns
        }
        self.default_limit = default_limit

    @staticmethod
    def extract_clean_sql(raw_text: str) -> str:
        """
        Extrae la sentencia SQL limpia desde la salida cruda del modelo de lenguaje,
        eliminando bloques Markdown (```sql ... ```) y comentarios introductorios.
        """
        text = raw_text.strip()
        if not text:
            return ""

        # Extraer contenido dentro de bloques ```sql ... ``` o ``` ... ```
        fenced_match = re.search(r"```(?:sql|mysql|mariadb)?\s*(.*?)```", text, re.S | re.I)
        if fenced_match:
            text = fenced_match.group(1).strip()

        # Si el modelo antepuso texto antes de SELECT / WITH, recortar desde la palabra clave
        kw_match = re.search(
            r"\b(SELECT|WITH|INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT)\b",
            text,
            re.I,
        )
        if kw_match and kw_match.start() > 0:
            prefix = text[: kw_match.start()].strip()
            if not prefix.startswith("--") and not prefix.startswith("/*"):
                text = text[kw_match.start() :].strip()

        return text.rstrip(";").strip()

    def _is_pure_aggregation_without_groupby(self, root_expr: exp.Expression) -> bool:
        """
        Determina si la consulta raíz es una agregación pura (ej. SELECT COUNT(*), AVG(papa) ...)
        sin cláusula GROUP BY (por lo que siempre devuelve exactamente 1 fila y no requiere LIMIT).
        """
        if not isinstance(root_expr, exp.Select):
            return False
        if root_expr.args.get("group") is not None:
            return False

        has_agg = any(
            isinstance(node, self.AGGREGATE_NODE_TYPES) for node in root_expr.walk()
        )
        if not has_agg:
            return False

        # Verificar que todas las expresiones del SELECT contengan una función de agregación
        for proj in root_expr.expressions:
            proj_has_agg = any(
                isinstance(node, self.AGGREGATE_NODE_TYPES) for node in proj.walk()
            )
            if not proj_has_agg:
                return False
        return True

    def validate(self, raw_sql: str) -> ValidationResult:
        """
        Ejecuta la validación estática completa del AST y retorna un `ValidationResult`.
        """
        clean_sql = self.extract_clean_sql(raw_sql)
        if not clean_sql:
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="SYNTAX_ERROR",
                error_message="La sentencia SQL está vacía.",
                root_node="None",
            )

        # 0. Verificación temprana de marcadores o placeholders sin resolver tipo <[A-Z0-9_]+> o <...>
        if re.search(r"<[A-Za-z0-9_]+>|<\.\.\.>", clean_sql):
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="UNRESOLVED_PLACEHOLDER",
                error_message=(
                    "No uses marcadores entre < > (como <PROGRAMA_ID_DB>). Si hay valores reales detectados en el bloque "
                    "VALORES REALES ENCONTRADOS EN LA BASE DE DATOS o VALORES DE CATÁLOGO DETECTADOS PARA ESTA PREGUNTA, "
                    "usa obligatoriamente su 'id' exacto; si no hay ID disponible, filtra por texto usando p.programa LIKE '%...%'."
                ),
                root_node="PlaceholderError",
            )

        # 1. Parseo sintáctico con SQLGlot (dialecto mysql / MariaDB)
        try:
            expressions = [e for e in sqlglot.parse(clean_sql, read="mysql") if e is not None]
        except ParseError as exc:
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="SYNTAX_ERROR",
                error_message=f"Error de sintaxis SQL en dialecto MariaDB: {exc}",
                root_node="ParseError",
            )

        if len(expressions) != 1:
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="MUTATION_DETECTED",
                error_message=(
                    f"Se detectaron {len(expressions)} sentencias SQL. "
                    "Por seguridad solo se permite exactamente una (1) sentencia SELECT."
                ),
                root_node="MultipleStatements",
            )

        root_expr = expressions[0]
        root_name = root_expr.__class__.__name__

        # 2. Verificación de recorrido completo del AST buscando nodos de mutación / DDL / DCL
        for node in root_expr.walk():
            if isinstance(node, self.FORBIDDEN_AST_TYPES):
                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="MUTATION_DETECTED",
                    error_message=(
                        f"Alerta de seguridad (RF-06): Operación prohibida '{node.__class__.__name__}' "
                        "detectada en el AST. El sistema es de estricto solo lectura (SELECT)."
                    ),
                    root_node=root_name,
                )

        # Verificar que la raíz sea estrictamente Select o Union
        if not isinstance(root_expr, (exp.Select, exp.Union)):
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="MUTATION_DETECTED",
                error_message=(
                    f"Alerta de seguridad (RF-06): El nodo raíz del AST es '{root_name}'. "
                    "Únicamente se permiten consultas de lectura 'Select' o 'Union'."
                ),
                root_node=root_name,
            )

        # 3. Recolectar nombres de CTEs (WITH ...) para no confundirlos con tablas físicas
        cte_names: Set[str] = set()
        for cte in root_expr.find_all(exp.CTE):
            alias = cte.alias
            if alias:
                cte_names.add(alias.lower())

        # 4. Validar tablas físicas y construir mapa de alias -> tabla física
        alias_to_table: Dict[str, str] = {}
        referenced_tables: List[str] = []

        for tbl_node in root_expr.find_all(exp.Table):
            tname_raw = tbl_node.name
            if not tname_raw:
                continue
            tname_low = tname_raw.lower()
            if tname_low in cte_names:
                continue

            if tname_low not in self.table_map:
                valid_list = ", ".join(sorted(self.table_map.keys()))
                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="SCHEMA_MISMATCH",
                    error_message=(
                        f"La tabla '{tname_raw}' no existe en el catálogo institucional. "
                        f"Tablas válidas disponibles: [{valid_list}]."
                    ),
                    root_node=root_name,
                )

            referenced_tables.append(tname_low)
            alias_to_table[tname_low] = tname_low
            if tbl_node.alias:
                alias_to_table[tbl_node.alias.lower()] = tname_low

        # Recolectar alias de columnas definidos en SELECT (para permitirlos en GROUP BY / ORDER BY / HAVING)
        select_aliases: Set[str] = set()
        for alias_node in root_expr.find_all(exp.Alias):
            if alias_node.alias:
                select_aliases.add(alias_node.alias.lower())

        # 5. Validar columnas contra lista negra PII y contra el catálogo de las tablas invocadas
        validated_cols: List[str] = []
        for col_node in root_expr.find_all(exp.Column):
            col_name = col_node.name
            if not col_name or col_name == "*":
                continue
            col_low = col_name.lower()
            tbl_qualifier = col_node.table.lower() if col_node.table else ""
            validated_cols.append(f"{tbl_qualifier}.{col_name}" if tbl_qualifier else col_name)

            # 5a. Bloqueo de atributos PII (Privacy-by-Design)
            if col_low in self.FORBIDDEN_PII_COLUMNS:
                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="PII_VIOLATION",
                    error_message=(
                        f"Violación de Privacidad (Privacy-by-Design): La columna '{col_name}' "
                        "corresponde a un dato personal identificable (PII) eliminado del esquema. "
                        "Para conteo de estudiantes únicos utilice COUNT(DISTINCT historia_academica_id) "
                        "o COUNT(DISTINCT persona_id)."
                    ),
                    root_node=root_name,
                )

            # 5b. Verificación de existencia de columna en la tabla calificada
            if tbl_qualifier and tbl_qualifier in alias_to_table:
                real_table = alias_to_table[tbl_qualifier]
                valid_cols = self.table_columns_map[real_table]
                if col_low not in valid_cols:
                    cols_str = ", ".join(sorted(valid_cols))
                    hint = (
                        " Sugerencia: para filtrar vigencia activa en esta tabla use `activo = 1`."
                        if col_low == "estado" and "activo" in valid_cols
                        else (
                            " Sugerencia: la causal de bloqueo no es columna de 'bloqueo'; se encuentra en 'tipo_bloqueo.bloqueo' uniendo `JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id WHERE tb.bloqueo = '...'`."
                            if col_low in ("causa", "causal", "causa_bloqueo", "motivo") and real_table == "bloqueo"
                            else (
                                " Sugerencia: la tabla 'genero' NO tiene columna 'genero'; sus columnas son 'id' ('F', 'M', 'NB', 'ND', 'T') y 'descripcion' ('Femenino', 'Masculino'). Para filtrar mujeres use `pe.genero_id = 'F'` o `g.descripcion = 'Femenino'`."
                                if col_low == "genero" and real_table == "genero"
                                else ""
                            )
                        )
                    )
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            f"La columna '{col_node.table}.{col_name}' no existe en la tabla '{real_table}'. "
                            f"Columnas válidas en '{real_table}': [{cols_str}].{hint}"
                        ),
                        root_node=root_name,
                    )
            elif not tbl_qualifier and referenced_tables:
                # Si no tiene calificador de tabla, verificar que exista en alguna de las tablas de la consulta o sea un alias
                in_any_referenced = any(
                    col_low in self.table_columns_map[t] for t in referenced_tables
                )
                if not in_any_referenced and col_low not in select_aliases and not cte_names:
                    available_summary = "; ".join(
                        f"{t}: [{', '.join(sorted(self.table_columns_map[t]))}]"
                        for t in dict.fromkeys(referenced_tables)
                    )
                    has_activo = any("activo" in self.table_columns_map[t] for t in referenced_tables)
                    has_bloqueo = "bloqueo" in referenced_tables
                    has_genero = "genero" in referenced_tables
                    hint = (
                        " Sugerencia: la tabla consultada no tiene columna 'estado'; para filtrar registros activos use `WHERE activo = 1`."
                        if col_low == "estado" and has_activo
                        else (
                            " Sugerencia: la causal o motivo de bloqueo no es columna de 'bloqueo'; se encuentra en 'tipo_bloqueo.bloqueo' uniendo `JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id WHERE tb.bloqueo = '...'`."
                            if col_low in ("causa", "causal", "causa_bloqueo", "motivo") and has_bloqueo
                            else (
                                " Sugerencia: la tabla 'genero' NO tiene columna 'genero'; sus columnas son 'id' ('F', 'M', 'NB', 'ND', 'T') y 'descripcion' ('Femenino', 'Masculino'). Para filtrar mujeres use `pe.genero_id = 'F'` o `g.descripcion = 'Femenino'`."
                                if col_low == "genero" and has_genero
                                else ""
                            )
                        )
                    )
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            f"La columna '{col_name}' no existe en ninguna de las tablas consultadas "
                            f"({', '.join(dict.fromkeys(referenced_tables))}). "
                            f"Columnas disponibles: {available_summary}.{hint}"
                        ),
                        root_node=root_name,
                    )

        # 5c. Validación de tipos en comparaciones (prevenir comparar BIT/TINYINT con strings como activo = 'Activo')
        binary_flag_cols = {
            "activo",
            "bloqueo_activo",
            "cancelacion",
            "tiene_convenio",
            "es_definitivo",
            "historia_final",
            "matriculado_periodo_activo",
        }
        for eq_node in root_expr.find_all(exp.EQ):
            left, right = eq_node.left, eq_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                if left.name.lower() in binary_flag_cols:
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            f"La columna '{left.name}' es un indicador binario (BIT/TINYINT). "
                            f"Use `{left.name} = 1` o `{left.name} = 0` en lugar del literal de texto '{right.this}'."
                        ),
                        root_node=root_name,
                    )

        # 5d. Regla AST de Formato Canónico de Periodos: rechazar números romanos o periodos sin sufijo
        period_cols = {
            "periodo",
            "apertura",
            "convocatoria",
            "periodo_bloqueo",
            "periodo_desbloqueo",
            "periodo_egreso",
            "periodo_grado",
            "periodo_estado_final",
        }
        for pred_node in list(root_expr.find_all(exp.EQ)) + list(root_expr.find_all(exp.Like)):
            left, right = pred_node.left, pred_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                col_low_name = left.name.lower()
                lit_val = str(right.this).strip()
                if col_low_name in period_cols:
                    if re.search(r"\b20\d{2}-?(?:II|I)\b", lit_val, flags=re.IGNORECASE):
                        return ValidationResult(
                            is_valid=False,
                            sanitized_sql=None,
                            error_type="SCHEMA_MISMATCH",
                            error_message=(
                                f"El periodo '{lit_val}' contiene números romanos. "
                                "En MariaDB debe usar obligatoriamente el formato canónico 'YYYY-1S' o 'YYYY-2S' "
                                "(ej. '2024-2S')."
                            ),
                            root_node=root_name,
                        )
                    if re.match(r"^20\d{2}-[12]$", lit_val) and isinstance(pred_node, exp.EQ):
                        return ValidationResult(
                            is_valid=False,
                            sanitized_sql=None,
                            error_type="SCHEMA_MISMATCH",
                            error_message=(
                                f"El periodo '{lit_val}' no tiene sufijo de modalidad semestral. "
                                f"En MariaDB use `{left.sql(dialect='mysql')} = '{lit_val}S'` o "
                                f"`{left.sql(dialect='mysql')} LIKE '{lit_val}S%'`."
                            ),
                            root_node=root_name,
                        )

        # 5e. Regla AST de Filtrado por ID de Programa: evitar filtrar por `programa.programa = '...'` o `LIKE`
        for pred_node in list(root_expr.find_all(exp.EQ)) + list(root_expr.find_all(exp.Like)):
            left, right = pred_node.left, pred_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
                col_low_name = left.name.lower()
                tbl_q = left.table.lower() if left.table else ""
                real_t = alias_to_table.get(tbl_q, "")
                if col_low_name == "programa" and (real_t == "programa" or "programa" in referenced_tables):
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            "No filtre por el nombre textual en la columna `programa` (`p.programa = '...'` o `LIKE`), "
                            "ya que los nombres oficiales contienen espacios múltiples. "
                            "Use obligatoriamente el identificador exacto `p.id = '...'` o `programa_id = '...'` "
                            "indicado en la sección VALORES REALES ENCONTRADOS EN LA BASE DE DATOS."
                        ),
                        root_node=root_name,
                    )

        # 5f. Regla AST de Unión Asignatura-UAB: rechazar u.id = a.cod_uab para exigir u.cod_uab = a.cod_uab
        for eq_node in root_expr.find_all(exp.EQ):
            left, right = eq_node.left, eq_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                l_col, r_col = left.name.lower(), right.name.lower()
                l_tbl = alias_to_table.get(left.table.lower() if left.table else "", "")
                r_tbl = alias_to_table.get(right.table.lower() if right.table else "", "")
                if (l_col == "id" and l_tbl == "uab" and r_col == "cod_uab") or (
                    r_col == "id" and r_tbl == "uab" and l_col == "cod_uab"
                ):
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            "Para unir la tabla 'asignatura' con 'uab', la columna correspondiente en 'uab' "
                            "es `u.cod_uab` (código oficial de la unidad), NUNCA `u.id`. Use `ON u.cod_uab = a.cod_uab`."
                        ),
                        root_node=root_name,
                    )

        # 6. Protección de Cardinalidad: inyectar .limit(500) si no tiene LIMIT y no es agregación pura sin GROUP BY
        if root_expr.args.get("limit") is None and not self._is_pure_aggregation_without_groupby(root_expr):
            root_expr = root_expr.limit(self.default_limit)

        sanitized_sql = root_expr.sql(dialect="mysql") + ";"
        return ValidationResult(
            is_valid=True,
            sanitized_sql=sanitized_sql,
            error_type="NONE",
            error_message=None,
            root_node=root_name,
            tables=sorted(list(dict.fromkeys(referenced_tables))),
            columns=sorted(list(dict.fromkeys(validated_cols))),
        )
