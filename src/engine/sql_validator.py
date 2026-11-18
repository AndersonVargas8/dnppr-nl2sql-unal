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
from typing import Any, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src.core.config import settings
from src.schemas.metadata import ForeignKeyMetadata, SchemaCatalog, TableMetadata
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
        self.fk_map: Dict[Tuple[str, str], ForeignKeyMetadata] = {}
        for t in self.catalog.tables:
            for fk in t.foreign_keys:
                self.fk_map[(t.table_name.lower(), fk.column.lower())] = fk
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

    def validate(
        self,
        raw_sql: str,
        allow_program_like: bool = False,
        question: Optional[str] = None,
    ) -> ValidationResult:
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

        # 0a. Rechazo estricto de comentarios SQL (-- o /* ... */)
        if re.search(r"--|/\*", clean_sql):
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="SQL_COMMENTS_NOT_ALLOWED",
                error_message=(
                    "Está estrictamente prohibido incluir comentarios SQL (-- o /* ... */) en la consulta generada. "
                    "Genera únicamente código SQL ejecutable sin comentarios explicativos ni notas."
                ),
                root_node="CommentDetected",
            )

        # 0b. Verificación temprana de marcadores o placeholders sin resolver tipo <[A-Z0-9_]+> o <...>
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
        table_to_alias: Dict[str, str] = {}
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
                table_to_alias[tname_low] = tbl_node.alias.lower()
            elif tname_low not in table_to_alias:
                table_to_alias[tname_low] = tname_low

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
                        "es un dato personal identificable (PII) prohibido y eliminado del esquema. "
                        "NUNCA proyectes nombres, apellidos, documentos ni correos, ni hagas JOIN con la tabla 'persona' para obtener nombres. "
                        "Si la consulta pide un CONTEO, usa COUNT(DISTINCT historia_academica_id). "
                        "Si la consulta pide una LISTA o DETALLE por estudiante/egresado, proyecta exclusivamente el identificador interno "
                        "anónimo 'ha.id AS historia_academica_id' (o 'e.id AS egreso_id') junto con las métricas académicas solicitadas "
                        "(ej. ha.papa, conteo de matrículas)."
                    ),
                    root_node=root_name,
                )

            # 5b. Verificación de existencia de columna en la tabla calificada
            if tbl_qualifier and tbl_qualifier in alias_to_table:
                real_table = alias_to_table[tbl_qualifier]
                valid_cols = self.table_columns_map[real_table]
                if col_low not in valid_cols:
                    cols_str = ", ".join(sorted(valid_cols))
                    hint = ""
                    # Diagnóstico inteligente de llaves foráneas (<col_low>_id o <col_low>)
                    fk = (
                        self.fk_map.get((real_table, f"{col_low}_id"))
                        or self.fk_map.get((real_table, col_low))
                    )
                    if fk:
                        ref_cols = self.table_columns_map.get(fk.ref_table.lower(), set())
                        desc_col = (
                            col_low if col_low in ref_cols
                            else (
                                "descripcion" if "descripcion" in ref_cols
                                else (
                                    "bloqueo" if "bloqueo" in ref_cols
                                    else (
                                        fk.ref_table.lower() if fk.ref_table.lower() in ref_cols
                                        else fk.ref_column
                                    )
                                )
                            )
                        )
                        alias_map = {
                            "nivel": "n",
                            "facultad": "f",
                            "sede": "s",
                            "programa": "p",
                            "subacceso": "sa",
                            "tipo_subacceso": "tsa",
                            "acceso": "a",
                            "tipo_bloqueo": "tb",
                            "genero": "g",
                            "persona": "pe",
                            "matricula": "m",
                            "historia_academica": "ha",
                            "egreso": "e",
                            "admision": "ad",
                        }
                        ref_alias = alias_map.get(fk.ref_table.lower(), fk.ref_table[0].lower())
                        tbl_prefix = f"{col_node.table}." if col_node.table else ""
                        hint = (
                            f" Sugerencia: La columna '{tbl_prefix}{col_name}' no existe en '{real_table}', "
                            f"pero existe la llave foránea '{tbl_prefix}{fk.column}' -> '{fk.ref_table}.{fk.ref_column}'. "
                            f"Agrega 'JOIN {fk.ref_table} AS {ref_alias} ON {tbl_prefix}{fk.column} = {ref_alias}.{fk.ref_column}' "
                            f"y filtra o agrupa usando la columna descriptiva de '{fk.ref_table}' (ej. {ref_alias}.{desc_col})."
                        )
                    elif col_low == "estado" and "activo" in valid_cols:
                        hint = " Sugerencia: para filtrar vigencia activa en esta tabla use `activo = 1`."
                    elif col_low in ("causa", "causal", "causa_bloqueo", "motivo") and real_table == "bloqueo":
                        hint = " Sugerencia: la causal de bloqueo no es columna de 'bloqueo'; se encuentra en 'tipo_bloqueo.bloqueo' uniendo `JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id WHERE tb.bloqueo = '...'`."
                    elif col_low == "genero" and real_table == "genero":
                        hint = " Sugerencia: la tabla 'genero' NO tiene columna 'genero'; sus columnas son 'id' ('F', 'M', 'NB', 'ND', 'T') y 'descripcion' ('Femenino', 'Masculino'). Para filtrar mujeres use `pe.genero_id = 'F'` o `g.descripcion = 'Femenino'`."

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
                    hint = ""
                    fk_cand = None
                    fk_src = None
                    for t in referenced_tables:
                        cand = self.fk_map.get((t, f"{col_low}_id")) or self.fk_map.get((t, col_low))
                        if cand:
                            fk_cand = cand
                            fk_src = t
                            break
                    if fk_cand and fk_src:
                        ref_cols = self.table_columns_map.get(fk_cand.ref_table.lower(), set())
                        desc_col = (
                            col_low if col_low in ref_cols
                            else (
                                "descripcion" if "descripcion" in ref_cols
                                else (
                                    "bloqueo" if "bloqueo" in ref_cols
                                    else (
                                        fk_cand.ref_table.lower() if fk_cand.ref_table.lower() in ref_cols
                                        else fk_cand.ref_column
                                    )
                                )
                            )
                        )
                        alias_map = {
                            "nivel": "n",
                            "facultad": "f",
                            "sede": "s",
                            "programa": "p",
                            "subacceso": "sa",
                            "tipo_subacceso": "tsa",
                            "acceso": "a",
                            "tipo_bloqueo": "tb",
                            "genero": "g",
                            "persona": "pe",
                            "matricula": "m",
                            "historia_academica": "ha",
                            "egreso": "e",
                            "admision": "ad",
                        }
                        ref_alias = alias_map.get(fk_cand.ref_table.lower(), fk_cand.ref_table[0].lower())
                        src_alias = table_to_alias.get(fk_src, fk_src)
                        hint = (
                            f" Sugerencia: La columna '{col_name}' no existe en '{fk_src}', "
                            f"pero existe la llave foránea '{src_alias}.{fk_cand.column}' -> '{fk_cand.ref_table}.{fk_cand.ref_column}'. "
                            f"Agrega 'JOIN {fk_cand.ref_table} AS {ref_alias} ON {src_alias}.{fk_cand.column} = {ref_alias}.{fk_cand.ref_column}' "
                            f"y filtra o agrupa usando la columna descriptiva de '{fk_cand.ref_table}' (ej. {ref_alias}.{desc_col})."
                        )
                    elif col_low == "estado" and any("activo" in self.table_columns_map[t] for t in referenced_tables):
                        hint = " Sugerencia: la tabla consultada no tiene columna 'estado'; para filtrar registros activos use `WHERE activo = 1`."
                    elif col_low in ("causa", "causal", "causa_bloqueo", "motivo") and "bloqueo" in referenced_tables:
                        hint = " Sugerencia: la causal o motivo de bloqueo no es columna de 'bloqueo'; se encuentra en 'tipo_bloqueo.bloqueo' uniendo `JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id WHERE tb.bloqueo = '...'`."
                    elif col_low == "genero" and "genero" in referenced_tables:
                        hint = " Sugerencia: la tabla 'genero' NO tiene columna 'genero'; sus columnas son 'id' ('F', 'M', 'NB', 'ND', 'T') y 'descripcion' ('Femenino', 'Masculino'). Para filtrar mujeres use `pe.genero_id = 'F'` o `g.descripcion = 'Femenino'`."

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

        # 5d2. Regla AST de Filtro Temporal No Solicitado (UNSOLICITED_TEMPORAL_FILTER):
        # Si la pregunta del usuario no contiene ningún dígito de año (\b(19|20)\d{2}\b)
        # ni expresiones relativas (\b[uú]ltim[oa]s?\b), está PROHIBIDO filtrar por columnas de periodo en la cláusula WHERE.
        has_temporal_request = False
        if question:
            has_year_digit = bool(re.search(r"\b(19|20)\d{2}\b", question))
            has_relative_temporal = bool(re.search(r"\b[uú]ltim[oa]s?\b", question, flags=re.IGNORECASE))
            has_temporal_request = has_year_digit or has_relative_temporal

        if question and not has_temporal_request:
            for where_node in root_expr.find_all(exp.Where):
                for pred_node in (
                    list(where_node.find_all(exp.EQ))
                    + list(where_node.find_all(exp.Like))
                    + list(where_node.find_all(exp.Between))
                    + list(where_node.find_all(exp.In))
                    + list(where_node.find_all(exp.GTE))
                    + list(where_node.find_all(exp.LTE))
                    + list(where_node.find_all(exp.GT))
                    + list(where_node.find_all(exp.LT))
                ):
                    for col in pred_node.find_all(exp.Column):
                        if col.name.lower() in period_cols:
                            return ValidationResult(
                                is_valid=False,
                                sanitized_sql=None,
                                error_type="UNSOLICITED_TEMPORAL_FILTER",
                                error_message=(
                                    "La pregunta del usuario no especifica ningún año ni periodo. "
                                    "Elimina el filtro temporal de la cláusula WHERE y devuelve todos los periodos disponibles."
                                ),
                                root_node=root_name,
                            )

        # 5d3. Regla AST de Extracción de Año en Columnas VARCHAR de Periodo:
        # NUNCA usar YEAR(columna) sobre columnas de periodo ('YYYY-1S'/'YYYY-2S' VARCHAR).
        # En MariaDB/MySQL, YEAR() retorna NULL sobre strings no conformes a DATE.
        # Debe usarse obligatoriamente LEFT(columna, 4) para extraer o agrupar por año.
        year_nodes = (
            list(root_expr.find_all(exp.Year))
            + [a for a in root_expr.find_all(exp.Anonymous) if a.name.lower() == "year"]
            + list(root_expr.find_all(exp.Extract))
        )
        for year_func in year_nodes:
            for col in year_func.find_all(exp.Column):
                col_name_low = col.name.lower()
                if (
                    col_name_low in period_cols
                    or "periodo" in col_name_low
                    or "apertura" in col_name_low
                    or "convocatoria" in col_name_low
                ):
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="SCHEMA_MISMATCH",
                        error_message=(
                            f"La columna '{col.name}' es de tipo VARCHAR ('YYYY-1S'/'YYYY-2S'). "
                            f"NUNCA uses YEAR({col.sql(dialect='mysql')}). Usa obligatoriamente "
                            f"LEFT({col.sql(dialect='mysql')}, 4) para extraer, filtrar o agrupar por año."
                        ),
                        root_node=root_name,
                    )

        # 5e. Regla AST de Filtrado por ID de Programa: evitar filtrar por `programa.programa = '...'` o `LIKE`,
        # salvo cuando el usuario seleccionó explícitamente 'Ninguna de las anteriores' (allow_program_like=True)
        if not allow_program_like:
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

        # 5g. Regla AST de Unión Jerárquica: rechazar p.facultad_id = s.id
        for eq_node in root_expr.find_all(exp.EQ):
            left, right = eq_node.left, eq_node.right
            if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                l_col, r_col = left.name.lower(), right.name.lower()
                l_tbl = alias_to_table.get(left.table.lower() if left.table else "", "")
                r_tbl = alias_to_table.get(right.table.lower() if right.table else "", "")
                if (l_col == "facultad_id" and r_tbl == "sede" and r_col == "id") or (
                    r_col == "facultad_id" and l_tbl == "sede" and l_col == "id"
                ):
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="INVALID_JOIN",
                        error_message=(
                            "La columna 'facultad_id' es clave foránea hacia la tabla 'facultad', NO hacia 'sede'. "
                            "Para unir 'programa' con 'sede', debes unir primero con 'facultad' (`JOIN facultad AS f ON p.facultad_id = f.id`) "
                            "y luego con 'sede' (`JOIN sede AS s ON f.sede_id = s.id`)."
                        ),
                        root_node=root_name,
                    )

        # 5h. Regla AST de Contexto Institucional Obligatorio (MISSING_INSTITUTIONAL_CONTEXT):
        # Verifica mediante el AST qué tablas institucionales aparecen en la cláusula WHERE:
        # - Si se filtra por programa (p.* o programa_id), exige proyectar y agrupar por s.sede, f.facultad y p.programa.
        # - Si se filtra por facultad (f.* o facultad_id), exige proyectar y agrupar por s.sede y f.facultad.
        # - Si se filtra por sede (s.* o sede_id), exige proyectar y agrupar por s.sede.
        for where_node in root_expr.find_all(exp.Where):
            filters_programa = False
            filters_facultad = False
            filters_sede = False

            for col in where_node.find_all(exp.Column):
                col_name_low = col.name.lower()
                col_tbl_low = col.table.lower() if col.table else ""
                real_t = alias_to_table.get(col_tbl_low, col_tbl_low)

                if real_t == "programa" or col_name_low in ("programa_id", "cod_programa"):
                    filters_programa = True
                elif real_t == "facultad" or col_name_low in ("facultad_id", "cod_facultad"):
                    filters_facultad = True
                elif real_t == "sede" or col_name_low in ("sede_id", "cod_sede"):
                    filters_sede = True

            if not (filters_programa or filters_facultad or filters_sede):
                continue

            # Inspeccionar SELECT
            select_has_programa = False
            select_has_facultad = False
            select_has_sede = False

            for s in root_expr.selects:
                for col in s.find_all(exp.Column):
                    col_name_low = col.name.lower()
                    col_tbl_low = col.table.lower() if col.table else ""
                    real_t = alias_to_table.get(col_tbl_low, col_tbl_low)

                    if (real_t == "programa" and col_name_low in ("programa", "cod_programa")) or col_name_low == "programa":
                        select_has_programa = True
                    elif (real_t == "facultad" and col_name_low in ("facultad", "cod_facultad")) or col_name_low == "facultad":
                        select_has_facultad = True
                    elif (real_t == "sede" and col_name_low in ("sede", "cod_sede")) or col_name_low == "sede":
                        select_has_sede = True

            # Inspeccionar GROUP BY si la consulta tiene agregaciones
            has_aggregation = bool(list(root_expr.find_all(self.AGGREGATE_NODE_TYPES)))
            group_has_programa = not has_aggregation
            group_has_facultad = not has_aggregation
            group_has_sede = not has_aggregation

            if has_aggregation:
                group_node = root_expr.find(exp.Group)
                if group_node:
                    for g in group_node.expressions:
                        for col in g.find_all(exp.Column):
                            col_name_low = col.name.lower()
                            col_tbl_low = col.table.lower() if col.table else ""
                            real_t = alias_to_table.get(col_tbl_low, col_tbl_low)

                            if (real_t == "programa" and col_name_low in ("programa", "id", "cod_programa")) or col_name_low == "programa":
                                group_has_programa = True
                            elif (real_t == "facultad" and col_name_low in ("facultad", "id", "cod_facultad")) or col_name_low == "facultad":
                                group_has_facultad = True
                            elif (real_t == "sede" and col_name_low in ("sede", "id", "cod_sede")) or col_name_low == "sede":
                                group_has_sede = True

            missing_context = False
            ref_set = set(referenced_tables)
            if filters_programa:
                tables_ok = {"programa", "facultad", "sede"}.issubset(ref_set)
                if not (tables_ok and select_has_programa and select_has_facultad and select_has_sede and group_has_programa and group_has_facultad and group_has_sede):
                    missing_context = True
            elif filters_facultad:
                tables_ok = {"facultad", "sede"}.issubset(ref_set)
                if not (tables_ok and select_has_facultad and select_has_sede and group_has_facultad and group_has_sede):
                    missing_context = True
            elif filters_sede:
                tables_ok = "sede" in ref_set
                if not (tables_ok and select_has_sede and group_has_sede):
                    missing_context = True

            if missing_context:
                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="MISSING_INSTITUTIONAL_CONTEXT",
                    error_message=(
                        "Regla institucional obligatoria: al filtrar por programa debes proyectar y agrupar "
                        "por s.sede, f.facultad y p.programa; al filtrar por facultad debes proyectar s.sede y f.facultad; "
                        "al filtrar por sede debes proyectar s.sede. "
                        "OBLIGATORIO: Agrega los JOINs 'JOIN facultad AS f ON p.facultad_id = f.id JOIN sede AS s ON f.sede_id = s.id', "
                        "proyecta en SELECT 's.sede AS nombre_sede, f.facultad AS nombre_facultad, p.programa AS nombre_programa' "
                        "y agrúpalos en GROUP BY."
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

    def verify_filter_ids_exist(
        self,
        sql: str,
        db_executor: Any,
        question: Optional[str] = None,
    ) -> ValidationResult:
        """Compuerta determinista delegada para verificar existencia de IDs en MariaDB."""
        return verify_filter_ids_exist(sql, db_executor, question=question)

    def repair_institutional_context(self, sql_str: str) -> Optional[str]:
        """
        Repara determinísticamente el AST SQL cuando se detecta `MISSING_INSTITUTIONAL_CONTEXT`:
        1. Inyecta los JOINs faltantes hacia `facultad` y `sede` a partir de `programa` (o `facultad` hacia `sede`).
        2. Inyecta en SELECT las columnas jerárquicas requeridas (`s.sede AS nombre_sede`, `f.facultad AS nombre_facultad`, `p.programa AS nombre_programa`).
        3. Si la consulta tiene funciones agregadas o ya posee GROUP BY, inyecta dichas columnas en el GROUP BY.
        Retorna la sentencia SQL reparada, o None si no fue posible reparar el AST.
        """
        try:
            clean_sql = re.sub(r"^```(?:sql)?\s*", "", sql_str.strip(), flags=re.IGNORECASE)
            clean_sql = re.sub(r"\s*```$", "", clean_sql.strip())

            tree = sqlglot.parse_one(clean_sql, read="mysql")
            if not isinstance(tree, exp.Select):
                select_expr = tree.find(exp.Select)
                if not select_expr:
                    return None
                tree = select_expr

            # 1. Mapear alias y tablas existentes
            alias_to_table: Dict[str, str] = {}
            table_to_alias: Dict[str, str] = {}
            for table_expr in tree.find_all(exp.Table):
                t_name = table_expr.name.lower()
                alias = table_expr.alias_or_name.lower()
                alias_to_table[alias] = t_name
                alias_to_table[t_name] = t_name
                if t_name not in table_to_alias:
                    table_to_alias[t_name] = alias

            # 2. Detectar filtros institucionales en WHERE
            filters_programa = False
            filters_facultad = False
            filters_sede = False

            for where_node in tree.find_all(exp.Where):
                for col in where_node.find_all(exp.Column):
                    col_name_low = col.name.lower()
                    col_tbl_low = col.table.lower() if col.table else ""
                    real_t = alias_to_table.get(col_tbl_low, col_tbl_low)
                    if real_t == "programa" or col_name_low in ("programa_id", "cod_programa"):
                        filters_programa = True
                    elif real_t == "facultad" or col_name_low in ("facultad_id", "cod_facultad"):
                        filters_facultad = True
                    elif real_t == "sede" or col_name_low in ("sede_id", "cod_sede"):
                        filters_sede = True

            if not (filters_programa or filters_facultad or filters_sede):
                return None

            existing_tables = set(alias_to_table.values())

            # 3. Inyectar JOINs faltantes
            if filters_programa:
                if "programa" not in existing_tables:
                    for t, a in list(table_to_alias.items()):
                        if t in ("matricula", "historia_academica", "admision", "linea_acta", "asignatura", "egreso"):
                            dummy = sqlglot.parse_one(f"SELECT * FROM t JOIN programa AS p ON {a}.programa_id = p.id", read="mysql")
                            tree.append("joins", dummy.find(exp.Join))
                            alias_to_table["p"] = "programa"
                            table_to_alias["programa"] = "p"
                            existing_tables.add("programa")
                            break

                p_alias = table_to_alias.get("programa", "p")
                if "facultad" not in existing_tables:
                    dummy = sqlglot.parse_one(f"SELECT * FROM t JOIN facultad AS f ON {p_alias}.facultad_id = f.id", read="mysql")
                    tree.append("joins", dummy.find(exp.Join))
                    alias_to_table["f"] = "facultad"
                    table_to_alias["facultad"] = "f"
                    existing_tables.add("facultad")

                f_alias = table_to_alias.get("facultad", "f")
                if "sede" not in existing_tables:
                    dummy = sqlglot.parse_one(f"SELECT * FROM t JOIN sede AS s ON {f_alias}.sede_id = s.id", read="mysql")
                    tree.append("joins", dummy.find(exp.Join))
                    alias_to_table["s"] = "sede"
                    table_to_alias["sede"] = "s"
                    existing_tables.add("sede")

            elif filters_facultad:
                f_alias = table_to_alias.get("facultad", "f")
                if "sede" not in existing_tables:
                    dummy = sqlglot.parse_one(f"SELECT * FROM t JOIN sede AS s ON {f_alias}.sede_id = s.id", read="mysql")
                    tree.append("joins", dummy.find(exp.Join))
                    alias_to_table["s"] = "sede"
                    table_to_alias["sede"] = "s"
                    existing_tables.add("sede")

            p_alias = table_to_alias.get("programa", "p")
            f_alias = table_to_alias.get("facultad", "f")
            s_alias = table_to_alias.get("sede", "s")

            # 4. Inspeccionar columnas existentes en SELECT
            select_has_prog = False
            select_has_fac = False
            select_has_sede = False

            for s in tree.selects:
                for col in s.find_all(exp.Column):
                    col_name_low = col.name.lower()
                    col_tbl_low = col.table.lower() if col.table else ""
                    real_t = alias_to_table.get(col_tbl_low, col_tbl_low)
                    if (real_t == "programa" and col_name_low in ("programa", "cod_programa")) or col_name_low == "programa":
                        select_has_prog = True
                    elif (real_t == "facultad" and col_name_low in ("facultad", "cod_facultad")) or col_name_low == "facultad":
                        select_has_fac = True
                    elif (real_t == "sede" and col_name_low in ("sede", "cod_sede")) or col_name_low == "sede":
                        select_has_sede = True

            cols_to_select = []
            if filters_programa:
                if not select_has_prog:
                    cols_to_select.append((f"{p_alias}.programa", "nombre_programa"))
                if not select_has_fac:
                    cols_to_select.append((f"{f_alias}.facultad", "nombre_facultad"))
                if not select_has_sede:
                    cols_to_select.append((f"{s_alias}.sede", "nombre_sede"))
            elif filters_facultad:
                if not select_has_fac:
                    cols_to_select.append((f"{f_alias}.facultad", "nombre_facultad"))
                if not select_has_sede:
                    cols_to_select.append((f"{s_alias}.sede", "nombre_sede"))
            elif filters_sede:
                if not select_has_sede:
                    cols_to_select.append((f"{s_alias}.sede", "nombre_sede"))

            for expr_str, alias_str in cols_to_select:
                dummy_sel = sqlglot.parse_one(f"SELECT {expr_str} AS {alias_str} FROM t", read="mysql")
                tree.expressions.insert(0, dummy_sel.selects[0])

            # 5. Inspeccionar y actualizar GROUP BY
            has_agg = bool(list(tree.find_all(self.AGGREGATE_NODE_TYPES)))
            group_node = tree.find(exp.Group)

            if has_agg or group_node:
                group_has_prog = False
                group_has_fac = False
                group_has_sede = False

                if group_node:
                    for g in group_node.expressions:
                        for col in g.find_all(exp.Column):
                            col_name_low = col.name.lower()
                            col_tbl_low = col.table.lower() if col.table else ""
                            real_t = alias_to_table.get(col_tbl_low, col_tbl_low)
                            if (real_t == "programa" and col_name_low in ("programa", "id", "cod_programa")) or col_name_low == "programa":
                                group_has_prog = True
                            elif (real_t == "facultad" and col_name_low in ("facultad", "id", "cod_facultad")) or col_name_low == "facultad":
                                group_has_fac = True
                            elif (real_t == "sede" and col_name_low in ("sede", "id", "cod_sede")) or col_name_low == "sede":
                                group_has_sede = True

                cols_to_group = []
                if filters_programa:
                    if not group_has_prog:
                        cols_to_group.append(f"{p_alias}.programa")
                    if not group_has_fac:
                        cols_to_group.append(f"{f_alias}.facultad")
                    if not group_has_sede:
                        cols_to_group.append(f"{s_alias}.sede")
                elif filters_facultad:
                    if not group_has_fac:
                        cols_to_group.append(f"{f_alias}.facultad")
                    if not group_has_sede:
                        cols_to_group.append(f"{s_alias}.sede")
                elif filters_sede:
                    if not group_has_sede:
                        cols_to_group.append(f"{s_alias}.sede")

                if cols_to_group:
                    existing_exprs = list(group_node.expressions) if group_node else []
                    new_group_exprs = []
                    for c_str in reversed(cols_to_group):
                        dummy_g = sqlglot.parse_one(f"SELECT * FROM t GROUP BY {c_str}", read="mysql")
                        new_group_exprs.append(dummy_g.find(exp.Group).expressions[0])
                    for ge in existing_exprs:
                        if ge not in new_group_exprs:
                            new_group_exprs.append(ge)
                    tree.set("group", exp.Group(expressions=new_group_exprs))

            return tree.sql(dialect="mysql") + ";"
        except Exception:
            return None


CATALOG_ID_CONFIG: Dict[str, Dict[str, Any]] = {
    "programa": {
        "id_cols": {"id", "programa_id", "cod_programa"},
        "desc_cols": {"programa"},
        "query": "SELECT id, programa FROM programa WHERE id = %s LIMIT 1;",
        "code_query": "SELECT cod_programa, programa FROM programa WHERE cod_programa = %s LIMIT 1;",
    },
    "sede": {
        "id_cols": {"id", "sede_id", "cod_sede"},
        "desc_cols": {"sede"},
        "query": "SELECT id, sede FROM sede WHERE id = %s LIMIT 1;",
        "code_query": "SELECT cod_sede, sede FROM sede WHERE cod_sede = %s LIMIT 1;",
    },
    "facultad": {
        "id_cols": {"id", "facultad_id"},
        "desc_cols": {"facultad"},
        "query": "SELECT id, facultad FROM facultad WHERE id = %s LIMIT 1;",
    },
    "uab": {
        "id_cols": {"id", "uab_id", "cod_uab"},
        "desc_cols": {"uab"},
        "query": "SELECT id, uab FROM uab WHERE id = %s LIMIT 1;",
        "code_query": "SELECT cod_uab, uab FROM uab WHERE cod_uab = %s LIMIT 1;",
    },
    "asignatura": {
        "id_cols": {"id", "asignatura_id", "cod_asignatura"},
        "desc_cols": {"nombre"},
        "query": "SELECT id, nombre FROM asignatura WHERE id = %s LIMIT 1;",
    },
    "acceso": {
        "id_cols": {"id", "acceso_id"},
        "desc_cols": {"acceso"},
        "query": "SELECT id, acceso FROM acceso WHERE id = %s LIMIT 1;",
    },
    "tipo_acceso": {
        "id_cols": {"id", "tipo_acceso_id"},
        "desc_cols": {"tipo_acceso"},
        "query": "SELECT id, tipo_acceso FROM tipo_acceso WHERE id = %s LIMIT 1;",
    },
    "tipo_subacceso": {
        "id_cols": {"id", "tipo_subacceso_id"},
        "desc_cols": {"tipo_subacceso"},
        "query": "SELECT id, tipo_subacceso FROM tipo_subacceso WHERE id = %s LIMIT 1;",
    },
    "subacceso": {
        "id_cols": {"id", "subacceso_id"},
        "desc_cols": {"subacceso", "subtipo_subacceso"},
        "query": "SELECT id, subtipo_subacceso FROM subacceso WHERE id = %s LIMIT 1;",
    },
    "tipo_bloqueo": {
        "id_cols": {"id", "tipo_bloqueo_id"},
        "desc_cols": {"bloqueo"},
        "query": "SELECT id, bloqueo FROM tipo_bloqueo WHERE id = %s LIMIT 1;",
    },
    "estado_academico": {
        "id_cols": {"id"},
        "desc_cols": {"estado"},
        "query": "SELECT id, estado FROM estado_academico WHERE id = %s LIMIT 1;",
    },
    "historia_academica": {
        "id_cols": {"id"},
        "desc_cols": {"estado"},
        "query": "SELECT 1 FROM historia_academica WHERE estado = %s LIMIT 1;",
    },
}

COLUMN_TO_TABLE: Dict[str, str] = {
    "programa_id": "programa",
    "sede_id": "sede",
    "facultad_id": "facultad",
    "cod_sede": "sede",
    "cod_programa": "programa",
    "uab_id": "uab",
    "cod_uab": "uab",
    "asignatura_id": "asignatura",
    "cod_asignatura": "asignatura",
    "acceso_id": "acceso",
    "tipo_acceso_id": "tipo_acceso",
    "subacceso_id": "subacceso",
    "tipo_subacceso_id": "tipo_subacceso",
    "tipo_bloqueo_id": "tipo_bloqueo",
}


def _user_mentioned_sede_in_question(question: Optional[str]) -> bool:
    """Verifica si la pregunta formulada por el usuario menciona explícitamente una sede."""
    if not question:
        return False
    from src.rag.value_prober import DatabaseValueProber

    norm_q = DatabaseValueProber._normalize_text(question)
    tokens = set(norm_q.split())
    for tok in tokens:
        if tok in DatabaseValueProber.SEDE_TOKENS:
            return True
    try:
        prober = DatabaseValueProber()
        sedes = prober._get_sedes_catalog()
        for s in sedes:
            key_tokens = [t for t in s["_norm_name"].split() if t not in ("sede", "de", "la")]
            if any(t in tokens for t in key_tokens):
                return True
    except Exception:
        pass
    return False


def verify_filter_ids_exist(
    sql: str,
    db_executor: Any,
    question: Optional[str] = None,
) -> ValidationResult:
    """
    Compuerta determinista de verificación de existencia en MariaDB:
    1. Parsea el SQL con sqlglot y recorre los nodos exp.EQ e exp.In en la cláusula WHERE.
    2. Detecta cualquier filtro sobre identificadores de catálogo (programa.id/p.id, sede.id/s.id, etc.).
    3. Para cada igualdad detectada, ejecuta una consulta rápida de verificación en MariaDB.
       Si el ID no existe (0 filas devueltas), aborta y retorna error_type='NON_EXISTENT_ID'.
    4. Si el ID existe, verifica además que si el usuario NO mencionó una sede en la pregunta,
       el SQL no esté filtrando arbitrariamente por s.id o s.sede (error_type='UNWANTED_SEDE_FILTER').
    """
    try:
        ast = sqlglot.parse_one(sql, read="mysql")
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            sanitized_sql=None,
            error_type="SYNTAX_ERROR",
            error_message=f"Error al parsear SQL para verificación de IDs: {exc}",
            root_node="ParseError",
        )

    where = ast.find(exp.Where)
    if not where:
        return ValidationResult(is_valid=True, sanitized_sql=sql)

    alias_to_table: Dict[str, str] = {}
    for tbl in ast.find_all(exp.Table):
        t_name = tbl.name.lower()
        t_alias = tbl.alias.lower() if tbl.alias else t_name
        alias_to_table[t_alias] = t_name
        alias_to_table[t_name] = t_name

    has_sede_in_q = _user_mentioned_sede_in_question(question)

    pairs: List[Tuple[exp.Column, str]] = []
    for eq in where.find_all(exp.EQ):
        if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Literal):
            pairs.append((eq.left, str(eq.right.this)))
        elif isinstance(eq.right, exp.Column) and isinstance(eq.left, exp.Literal):
            pairs.append((eq.right, str(eq.left.this)))

    for in_expr in where.find_all(exp.In):
        if isinstance(in_expr.this, exp.Column):
            for lit in in_expr.expressions:
                if isinstance(lit, exp.Literal):
                    pairs.append((in_expr.this, str(lit.this)))

    for col_node, val in pairs:
        col_name = col_node.name.lower()
        col_tbl_alias = col_node.table.lower() if col_node.table else None
        real_tbl = alias_to_table.get(col_tbl_alias) if col_tbl_alias else None

        # 1. Bloqueo determinista de filtros de sede no solicitados por el usuario
        is_sede_filter = (
            real_tbl == "sede"
            or col_name in ("sede", "sede_id", "cod_sede")
            or (col_tbl_alias in ("s", "sede") and col_name in ("id", "sede", "cod_sede"))
        )
        if is_sede_filter and not has_sede_in_q:
            return ValidationResult(
                is_valid=False,
                sanitized_sql=None,
                error_type="UNWANTED_SEDE_FILTER",
                error_message=(
                    f"El usuario NO mencionó ninguna sede en su pregunta ('{question}'). "
                    f"Está PROHIBIDO filtrar arbitrariamente por sede ({col_node.sql()} = '{val}'). "
                    "Elimina el filtro de sede (ni s.id ni s.sede) y agrupa por p.programa o las dimensiones solicitadas."
                ),
                root_node="UnwantedSedeFilter",
            )

        # 2. Resolución de tabla y columna destino para verificación de existencia en MariaDB
        target_tbl = None
        target_col = None
        if col_name in COLUMN_TO_TABLE:
            target_tbl = COLUMN_TO_TABLE[col_name]
            target_col = "cod_" + target_tbl if col_name.startswith("cod_") else "id"
        elif real_tbl in CATALOG_ID_CONFIG:
            cfg = CATALOG_ID_CONFIG[real_tbl]
            if col_name in cfg["id_cols"]:
                target_tbl = real_tbl
                target_col = col_name
            elif col_name in cfg.get("desc_cols", set()):
                target_tbl = real_tbl
                target_col = col_name

        if target_tbl and target_col:
            check_sql = f"SELECT 1 FROM `{target_tbl}` WHERE `{target_col}` = %s LIMIT 1;"
            try:
                _, rows = db_executor.execute_query(check_sql, (val,))
            except Exception as exc:
                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="DB_VERIFICATION_ERROR",
                    error_message=f"Error al verificar existencia de ID o valor en MariaDB: {exc}",
                    root_node="DBVerificationError",
                )
            if not rows:
                if target_tbl in ("subacceso", "tipo_subacceso", "acceso", "tipo_acceso"):
                    return ValidationResult(
                        is_valid=False,
                        sanitized_sql=None,
                        error_type="VALUE_NOT_FOUND",
                        error_message=(
                            f"El filtro {col_node.sql(dialect='mysql')} = '{val}' devuelve 0 coincidencias en la tabla '{target_tbl}'. "
                            f"No mezcles el nombre del programa con el subacceso. Usa los IDs reales listados en "
                            f"VALORES REALES ENCONTRADOS EN LA BASE DE DATOS (ej. p.id = ... para el programa y sa.id IN (...) para el subacceso)."
                        ),
                        root_node="ValueNotFound",
                    )

                matching_records_lines: List[str] = []
                if target_tbl == "programa":
                    try:
                        from src.rag.value_prober import DatabaseValueProber

                        prober = DatabaseValueProber(db_executor)
                        cand_tokens, _, _ = prober.extract_candidate_info(question or "")
                        # 1. Coincidencias difusas cacheadas
                        all_progs = prober._get_programas_catalog()
                        scored = []
                        for p in all_progs:
                            sc = (
                                prober._compute_fuzzy_score(cand_tokens, p["_norm_name"])
                                if cand_tokens
                                else 0.0
                            )
                            if sc >= 70.0:
                                scored.append((sc, p))
                        scored.sort(key=lambda x: x[0], reverse=True)
                        for _, p in scored[:5]:
                            matching_records_lines.append(
                                f"id='{p['id']}', programa='{p['programa']}', nivel='{p['nivel']}', sede='{p['sede']}'"
                            )
                        # 2. Si no hubo coincidencias difusas, buscar por LIKE en MariaDB
                        if not matching_records_lines and cand_tokens:
                            for tok in cand_tokens:
                                if len(tok) >= 3:
                                    sql_find = """
                                        SELECT p.id, p.programa, COALESCE(n.nivel, 'Sin nivel') AS nivel,
                                               COALESCE(s.sede, 'Sin sede') AS sede
                                        FROM programa AS p
                                        LEFT JOIN nivel AS n ON p.nivel_id = n.id
                                        LEFT JOIN facultad AS f ON p.facultad_id = f.id
                                        LEFT JOIN sede AS s ON f.sede_id = s.id
                                        WHERE p.programa LIKE %s AND p.activo = 1
                                        LIMIT 5;
                                    """
                                    _, f_rows = db_executor.execute_query(sql_find, (f"%{tok}%",))
                                    for fr in f_rows:
                                        matching_records_lines.append(
                                            f"id='{fr['id']}', programa='{fr['programa']}', nivel='{fr['nivel']}', sede='{fr['sede']}'"
                                        )
                    except Exception:
                        pass

                if matching_records_lines:
                    list_str = "\n".join(
                        f"  - {line}" for line in list(dict.fromkeys(matching_records_lines))[:5]
                    )
                    first_id = matching_records_lines[0].split()[0].replace("id='", "").rstrip("',")
                    hint_msg = (
                        f"\nRegistros reales encontrados en MariaDB relacionados con tu consulta:\n{list_str}\n"
                        f"Prohibido volver a escribir {col_node.sql()} = '...' si no está en esta lista; "
                        f"usa EXCLUSIVAMENTE un ID real de la lista anterior (ej. {col_node.sql()} = '{first_id}') "
                        f"o usa p.programa LIKE '%...%' en su lugar."
                    )
                else:
                    hint_msg = (
                        f" Usa EXCLUSIVAMENTE los IDs listados en VALORES REALES ENCONTRADOS EN LA BASE DE DATOS "
                        "o filtra por nombre usando LIKE."
                    )

                return ValidationResult(
                    is_valid=False,
                    sanitized_sql=None,
                    error_type="NON_EXISTENT_ID" if target_col in ("id", "cod_programa", "cod_sede", "cod_uab") else "VALUE_NOT_FOUND",
                    error_message=(
                        f"El identificador o valor {col_node.sql()} = '{val}' NO EXISTE en la tabla '{target_tbl}' de MariaDB.{hint_msg}"
                    ),
                    root_node="NonExistentID" if target_col in ("id", "cod_programa", "cod_sede", "cod_uab") else "ValueNotFound",
                )

    return ValidationResult(is_valid=True, sanitized_sql=sql)
