"""
Explicador Determinista de Consultas SQL para Usuarios No Técnicos (`src/engine/query_explainer.py`).

Analiza el Árbol de Sintaxis Abstracta (AST) de SQLGlot de la sentencia SQL ejecutada
y traduce sus cláusulas (WHERE, GROUP BY, SELECT, ORDER BY, LIMIT) a un resumen
institucional en lenguaje natural amigable para usuarios administrativos no técnicos.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
import sqlglot
from sqlglot import exp

from src.rag.value_prober import DatabaseValueProber
from src.schemas.metadata import SchemaCatalog


class QueryExplainer:
    """
    Traduce deterministamente sentencias SQL generadas por el motor NL2SQL
    en una explicación clara y estructurada de los filtros, agrupaciones,
    conteos y métricas aplicadas, apta para directivos y analistas no técnicos.
    """

    def __init__(
        self,
        prober: Optional[DatabaseValueProber] = None,
        catalog: Optional[SchemaCatalog] = None,
    ) -> None:
        self.prober = prober
        self.catalog = catalog

    def _flatten_and_expressions(self, node: exp.Expression) -> List[exp.Expression]:
        """Aplana árboles binarios de conjunciones AND en una lista de predicados."""
        if isinstance(node, exp.And):
            return self._flatten_and_expressions(node.left) + self._flatten_and_expressions(node.right)
        if isinstance(node, exp.Paren):
            return self._flatten_and_expressions(node.this)
        return [node]

    def _clean_literal_val(self, val_str: str) -> str:
        """Remueve comillas y caracteres comodín LIKE."""
        val = val_str.strip("'\"")
        val = val.rstrip("%").rstrip("_")
        return val

    def _lookup_programa(self, prog_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_programas_catalog()
        norm_target = str(prog_id).strip().upper()
        for p in catalog:
            if str(p.get("id", "")).strip().upper() == norm_target or str(p.get("cod_programa", "")).strip() == norm_target:
                return p
        return None

    def _lookup_sede(self, sede_val: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_sedes_catalog()
        norm_target = str(sede_val).strip()
        for s in catalog:
            if str(s.get("id", "")).strip() == norm_target or str(s.get("cod_sede", "")).strip() == norm_target:
                return s
        return None

    def _lookup_facultad(self, fac_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_facultades_catalog()
        norm_target = str(fac_id).strip()
        for f in catalog:
            if str(f.get("id", "")).strip() == norm_target:
                return f
        return None

    def _lookup_uab(self, uab_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_uabs_catalog()
        norm_target = str(uab_id).strip()
        for u in catalog:
            if str(u.get("id", "")).strip() == norm_target:
                return u
        return None

    def _lookup_subacceso(self, sub_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_subacceso_catalog()
        norm_target = str(sub_id).strip()
        for sa in catalog:
            if str(sa.get("id", "")).strip() == norm_target:
                return sa
        return None

    def _lookup_acceso(self, acc_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_acceso_catalog()
        norm_target = str(acc_id).strip()
        for a in catalog:
            if str(a.get("id", "")).strip() == norm_target:
                return a
        return None

    def _lookup_tipo_bloqueo(self, bloq_id: str) -> Optional[Dict[str, Any]]:
        if not self.prober:
            return None
        catalog = self.prober._get_tipo_bloqueo_catalog()
        norm_target = str(bloq_id).strip()
        for tb in catalog:
            if str(tb.get("id", "")).strip() == norm_target:
                return tb
        return None

    def _explain_predicate(self, node: exp.Expression) -> Optional[str]:
        """Traduce un predicado individual del WHERE a lenguaje institucional amigable."""
        sql_repr = node.sql()

        # Condición IS NOT NULL de graduación: NOT e.periodo_grado IS NULL o e.periodo_grado IS NOT NULL
        if isinstance(node, exp.Not) and isinstance(node.this, exp.Is):
            is_node = node.this
            col_name = is_node.this.sql().lower()
            if "periodo_grado" in col_name and isinstance(is_node.expression, exp.Null):
                return "Condición de egreso: Estudiantes con grado formal registrado (periodo de grado oficial)"
        if isinstance(node, exp.Is) and isinstance(node.expression, exp.Null):
            return None

        # Igualdades
        if isinstance(node, exp.EQ):
            left_sql = node.left.sql().lower()
            right_raw = node.right.sql()
            val = self._clean_literal_val(right_raw)

            # Programa
            if "p.id" in left_sql or "programa_id" in left_sql or "p.cod_programa" in left_sql:
                prog = self._lookup_programa(val)
                if prog:
                    sede_suffix = f", {prog.get('sede')}" if prog.get("sede") else ""
                    return f"Programa curricular: {prog.get('programa')} (Código {prog.get('id')}{sede_suffix})"
                return f"Programa curricular: Identificador {val}"

            # Sede
            if "s.id" in left_sql or "sede_id" in left_sql or "cod_sede" in left_sql:
                sede = self._lookup_sede(val)
                if sede:
                    return f"Sede universitaria: {sede.get('sede')}"
                return f"Sede universitaria: Identificador {val}"

            # Facultad
            if "f.id" in left_sql or "facultad_id" in left_sql:
                fac = self._lookup_facultad(val)
                if fac:
                    return f"Facultad: {fac.get('facultad')}"
                return f"Facultad: Identificador {val}"

            # UAB
            if "uab.id" in left_sql or "uab_id" in left_sql:
                uab = self._lookup_uab(val)
                if uab:
                    return f"Unidad Académica Básica: {uab.get('uab')}"
                return f"Unidad Académica: Identificador {val}"

            # Subacceso / Modalidad
            if "subacceso_id" in left_sql or "sa.id" in left_sql:
                sa = self._lookup_subacceso(val)
                if sa:
                    subtipo = f" - {sa.get('subtipo_subacceso')}" if sa.get("subtipo_subacceso") else ""
                    return f"Modalidad de admisión / subacceso: {sa.get('subacceso')}{subtipo}"
                return f"Modalidad de subacceso: Identificador {val}"

            # Acceso
            if "acceso_id" in left_sql or "acceso.id" in left_sql:
                acc = self._lookup_acceso(val)
                if acc:
                    return f"Tipo de acceso: {acc.get('acceso')}"
                return f"Tipo de acceso: Identificador {val}"

            # Bloqueo
            if "bloqueo_id" in left_sql or "tipo_bloqueo.id" in left_sql:
                tb = self._lookup_tipo_bloqueo(val)
                if tb:
                    return f"Tipo de bloqueo académico: {tb.get('bloqueo')}"
                return f"Tipo de bloqueo: Identificador {val}"

            # Estado activo de matrícula
            if "es_activo" in left_sql:
                if val == "1" or val.lower() == "true":
                    return "Estado de matrícula: Estudiantes activos (con matrícula vigente)"
                return "Estado de matrícula: Estudiantes inactivos"

            # Periodo académico
            if "periodo" in left_sql:
                if "grado" in left_sql:
                    return f"Periodo de grado: {val}"
                return f"Periodo académico: {val}"

            # Nivel
            if "nivel_id" in left_sql or "n.id" in left_sql or "nivel" in left_sql:
                if val == "1" or "pregrado" in val.lower():
                    return "Nivel de formación: Pregrado"
                return f"Nivel de formación: {val}"

            # Subtipo subacceso
            if "subtipo_subacceso" in left_sql:
                return f"Subtipo de acceso: {val}"

            # Género
            if "genero" in left_sql:
                return f"Género: {val}"

            # Estrato
            if "estrato" in left_sql:
                return f"Estrato socioeconómico: {val}"

            # Calificación / Asignaturas reprobadas
            if "calificacion" in left_sql:
                if val == "RE":
                    return "Condición de asignatura: Reprobada ('RE')"
                return f"Calificación: {val}"

            return f"Filtro: {node.left.sql()} = {val}"

        # Operador LIKE (periodos semestrales o anuales)
        if isinstance(node, exp.Like):
            left_sql = node.this.sql().lower()
            val = self._clean_literal_val(node.expression.sql())
            if "periodo_grado" in left_sql:
                return f"Periodo de grado: {val}"
            if "periodo" in left_sql:
                if len(val) == 4 and val.isdigit():
                    return f"Año académico: {val}"
                return f"Periodo académico: {val}"
            return f"Filtro por coincidencia: {node.this.sql()} contiene '{val}'"

        # Operador BETWEEN
        if isinstance(node, exp.Between):
            left_sql = node.this.sql().lower()
            low = self._clean_literal_val(node.args.get("low").sql() if node.args.get("low") else "")
            high = self._clean_literal_val(node.args.get("high").sql() if node.args.get("high") else "")
            if "periodo" in left_sql:
                if "grado" in left_sql:
                    return f"Periodos de grado: Entre {low} y {high}"
                return f"Periodos académicos: Entre {low} y {high}"
            if "papa" in left_sql:
                return f"Promedio académico (PAPA): Entre {low} y {high}"
            return f"Rango: {node.this.sql()} entre {low} y {high}"

        # Operadores relacionales >=, <=, >, <
        if isinstance(node, (exp.GTE, exp.GT)):
            left_sql = node.left.sql().lower()
            val = self._clean_literal_val(node.right.sql())
            if "periodo_grado" in left_sql or "anio_grado" in left_sql:
                return f"Año de grado: A partir de {val} (inclusive)"
            if "periodo" in left_sql:
                return f"Año o periodo académico: A partir de {val}"
            if "papa" in left_sql:
                return f"Promedio académico (PAPA): Mayor o igual a {val}"
            return f"Filtro: {node.left.sql()} >= {val}"

        if isinstance(node, (exp.LTE, exp.LT)):
            left_sql = node.left.sql().lower()
            val = self._clean_literal_val(node.right.sql())
            if "calificacion" in left_sql:
                return f"Condición de calificación: Menor a {val} (asignaturas reprobadas)"
            if "periodo_grado" in left_sql:
                return f"Año de grado: Hasta {val}"
            if "periodo" in left_sql:
                return f"Año o periodo académico: Hasta {val}"
            if "papa" in left_sql:
                return f"Promedio académico (PAPA): Menor o igual a {val}"
            return f"Filtro: {node.left.sql()} <= {val}"

        # Operador IN
        if isinstance(node, exp.In):
            left_sql = node.this.sql().lower()
            raw_vals = [self._clean_literal_val(e.sql()) for e in node.expressions]
            vals_str = ", ".join(raw_vals)
            if "periodo" in left_sql:
                return f"Periodos académicos seleccionados: {vals_str}"
            return f"Filtro: {node.this.sql()} dentro de [{vals_str}]"

        return f"Condición: {sql_repr}"

    def extract_filters(self, tree: exp.Select) -> List[str]:
        """Extrae la lista de filtros aplicados en la cláusula WHERE."""
        where = tree.find(exp.Where)
        if not where or not where.this:
            return ["Ámbito institucional: Toda la universidad (sin filtros de sede ni de programa específico)"]

        conjuncts = self._flatten_and_expressions(where.this)
        filters: List[str] = []
        has_program = False
        has_sede = False

        for c in conjuncts:
            explained = self._explain_predicate(c)
            if explained:
                filters.append(explained)
                if "Programa curricular" in explained:
                    has_program = True
                if "Sede universitaria" in explained:
                    has_sede = True

        # Si no hubo filtro de programa ni de sede, explicitar que aplica a toda la universidad
        if not has_program and not has_sede:
            filters.append("Ámbito institucional: Toda la universidad (todas las sedes y programas)")

        return filters if filters else ["Consulta general sin filtros restrictivos"]

    def extract_groupings(self, tree: exp.Select) -> List[str]:
        """Extrae las dimensiones de agrupación aplicadas en GROUP BY."""
        group = tree.find(exp.Group)
        if not group or not group.expressions:
            # Verificar si hay funciones de agregación
            has_agg = any(
                isinstance(s.unalias(), (exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max))
                for s in tree.selects
            )
            if has_agg:
                return ["Total consolidado general (sin desagregación por periodo, sede o programa)"]
            return ["Listado detallado registro por registro (sin agrupamiento de filas)"]

        groupings: List[str] = []
        for g in group.expressions:
            sql_g = g.sql().lower()
            if "anio" in sql_g or "left(" in sql_g:
                if "grado" in sql_g:
                    groupings.append("Desglosado por año de graduación")
                else:
                    groupings.append("Desglosado por año calendario")
            elif "periodo_grado" in sql_g:
                groupings.append("Desglosado por periodo de grado")
            elif "periodo" in sql_g:
                groupings.append("Desglosado por periodo académico (semestre)")
            elif "p.programa" in sql_g or "programa" in sql_g:
                groupings.append("Desglosado por programa curricular")
            elif "s.sede" in sql_g or "sede" in sql_g:
                groupings.append("Desglosado por sede universitaria")
            elif "f.facultad" in sql_g or "facultad" in sql_g:
                groupings.append("Desglosado por facultad")
            elif "ha.id" in sql_g or "historia_academica_id" in sql_g:
                groupings.append("Desglosado por cada estudiante individual (historia académica única anonimizada)")
            elif "e.id" in sql_g or "egreso_id" in sql_g:
                groupings.append("Desglosado por cada egresado individual")
            elif "ha.papa" in sql_g or "papa" in sql_g:
                groupings.append("Desglosado por promedio académico (PAPA)")
            elif "subacceso" in sql_g:
                groupings.append("Desglosado por modalidad de admisión / subacceso")
            elif "acceso" in sql_g:
                groupings.append("Desglosado por tipo de acceso")
            elif "genero" in sql_g:
                groupings.append("Desglosado por género")
            elif "estrato" in sql_g:
                groupings.append("Desglosado por estrato socioeconómico")
            else:
                groupings.append(f"Desglosado por {g.sql()}")

        # Eliminar duplicados manteniendo orden
        seen: Set[str] = set()
        deduped: List[str] = []
        for grp in groupings:
            if grp not in seen:
                seen.add(grp)
                deduped.append(grp)

        return deduped

    def extract_metrics(self, tree: exp.Select) -> List[str]:
        """Extrae conteos, agregaciones y métricas analíticas proyectadas en el SELECT."""
        metrics: List[str] = []

        for s in tree.selects:
            unaliased = s.unalias()
            alias = s.alias.lower() if s.alias else ""
            sql_un = unaliased.sql().lower()

            # COUNT
            if isinstance(unaliased, exp.Count):
                is_distinct = bool(unaliased.args.get("distinct"))
                inner_sql = unaliased.this.sql().lower() if unaliased.this else ""

                if "ha.id" in inner_sql or "historia_academica" in inner_sql or "persona" in inner_sql:
                    metrics.append("Conteo de estudiantes únicos (historias académicas únicas)")
                elif "m.id" in inner_sql or "matricula" in inner_sql:
                    metrics.append("Conteo de matrículas cursadas")
                elif "e.id" in inner_sql or "egreso" in inner_sql:
                    metrics.append("Conteo total de graduados / egresos únicos")
                elif "la.id" in inner_sql or "linea_acta" in inner_sql or "reprobada" in alias:
                    metrics.append("Conteo de asignaturas reprobadas")
                elif inner_sql in ("*", "1") or not inner_sql:
                    metrics.append("Conteo total de registros encontrados")
                else:
                    dist_label = "únicos " if is_distinct else ""
                    metrics.append(f"Conteo de registros {dist_label}({inner_sql})")
                continue

            # AVG
            if isinstance(unaliased, exp.Avg):
                inner_sql = unaliased.this.sql().lower() if unaliased.this else ""
                if "papa" in inner_sql:
                    metrics.append("Promedio Académico Ponderado Acumulado (PAPA promedio)")
                elif "creditos" in inner_sql:
                    metrics.append("Promedio de créditos")
                else:
                    metrics.append(f"Promedio de {inner_sql}")
                continue

            # SUM
            if isinstance(unaliased, exp.Sum):
                inner_sql = unaliased.this.sql().lower() if unaliased.this else ""
                metrics.append(f"Suma total acumulada de {inner_sql}")
                continue

            # Proyecciones individuales relevantes para no técnicos
            if "ha.id" in sql_un or "historia_academica_id" in alias:
                metrics.append("Identificador anónimo de estudiante (historia_academica_id)")
            elif "ha.papa" in sql_un or "papa" in alias:
                metrics.append("Promedio académico acumulado (PAPA individual)")
            elif "p.programa" in sql_un or "nombre_programa" in alias:
                metrics.append("Nombre del programa curricular")
            elif "m.periodo" in sql_un and not isinstance(unaliased, exp.Count):
                metrics.append("Periodo académico registrado")
            elif "anio_grado" in alias or "anio" in alias:
                metrics.append("Año calendario proyectado")

        if not metrics:
            return ["Proyección de datos estándar según las columnas solicitadas"]

        # Eliminar duplicados manteniendo orden
        seen: Set[str] = set()
        deduped: List[str] = []
        for m in metrics:
            if m not in seen:
                seen.add(m)
                deduped.append(m)

        return deduped

    def extract_ordering_and_limit(self, tree: exp.Select) -> List[str]:
        """Extrae el criterio de ordenamiento y el límite de protección."""
        details: List[str] = []
        order = tree.find(exp.Order)
        if order and order.expressions:
            for o in order.expressions:
                sql_o = o.sql().lower()
                desc = "desc" in sql_o
                direction = "de mayor a menor" if desc else "de menor a mayor / cronológico"

                if "papa" in sql_o:
                    details.append(f"Ordenado por promedio académico (PAPA) {direction}")
                elif "periodo" in sql_o or "anio" in sql_o:
                    details.append(f"Ordenado cronológicamente por periodo o año ({direction})")
                elif "total" in sql_o or "conteo" in sql_o or "count" in sql_o:
                    details.append(f"Ordenado por cantidad de registros {direction}")
                else:
                    details.append(f"Ordenado por {o.sql()}")

        limit = tree.find(exp.Limit)
        if limit and limit.expression:
            lim_val = limit.expression.sql()
            details.append(f"Límite de seguridad institucional: Hasta {lim_val} registros")

        return details

    def explain_to_dict(self, sql: str) -> Dict[str, Any]:
        """Retorna un diccionario estructurado con el desglose de la consulta."""
        try:
            tree = sqlglot.parse_one(sql)
            if not isinstance(tree, exp.Select):
                select = tree.find(exp.Select)
                if not select:
                    return {
                        "filtros": ["Sentencia SQL no estándar"],
                        "agrupaciones": [],
                        "metricas": [],
                        "orden_y_limite": [],
                    }
                tree = select
        except Exception:
            return {
                "filtros": ["No fue posible analizar la estructura SQL"],
                "agrupaciones": [],
                "metricas": [],
                "orden_y_limite": [],
            }

        return {
            "filtros": self.extract_filters(tree),
            "agrupaciones": self.extract_groupings(tree),
            "metricas": self.extract_metrics(tree),
            "orden_y_limite": self.extract_ordering_and_limit(tree),
        }

    def explain_as_text(self, sql: str) -> str:
        """
        Genera un bloque de texto institucional claro y visualmente agradable
        para el usuario no técnico al final de la explicación.
        """
        info = self.explain_to_dict(sql)
        lines: List[str] = [
            "**Parámetros de la consulta aplicada:**",
            "• Filtros aplicados:",
        ]
        for f in info["filtros"]:
            lines.append(f"  - {f}")

        lines.append("• Agrupaciones y desglose:")
        for a in info["agrupaciones"]:
            lines.append(f"  - {a}")

        lines.append("• Conteos y métricas:")
        for m in info["metricas"]:
            lines.append(f"  - {m}")

        if info["orden_y_limite"]:
            lines.append("• Criterios de orden y límite:")
            for o in info["orden_y_limite"]:
                lines.append(f"  - {o}")

        return "\n".join(lines)
