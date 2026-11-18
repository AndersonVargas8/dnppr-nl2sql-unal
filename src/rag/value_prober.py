"""
Módulo de Sondeo Difuso de Catálogos (Active Value Grounding) - `src/rag/value_prober.py`.
Resuelve discrepancias léxicas entre el lenguaje natural informal del usuario
(abreviaturas como 'ing sistemas', ausencia de tildes o errores tipográficos como
'ingenieria sitemas') y los valores e identificadores oficiales almacenados en MariaDB.
"""

import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from rapidfuzz import fuzz as rf_fuzz

    HAS_RAPIDFUZZ = True
except ImportError:
    rf_fuzz = None
    HAS_RAPIDFUZZ = False

from src.engine.db_executor import MariaDBReadOnlyExecutor
from src.schemas.query import ClarificationOption, ClarificationPayload


class DatabaseValueProber:
    """
    Sondeador activo de valores de catálogo en MariaDB con normalización fonética/léxica,
    expansión de abreviaturas académicas y emparejamiento difuso (Fuzzy String Matching).
    """

    ABBREVIATIONS_MAP: Dict[str, str] = {
        "ing": "ingenieria",
        "ing.": "ingenieria",
        "ings": "ingenieria",
        "admin": "administracion",
        "adm": "administracion",
        "adm.": "administracion",
        "lic": "licenciatura",
        "lic.": "licenciatura",
        "esp": "especializacion",
        "esp.": "especializacion",
        "maest": "maestria",
        "msc": "maestria",
        "doc": "doctorado",
        "phd": "doctorado",
        "sist": "sistemas",
        "comp": "computacion",
        "arq": "arquitectura",
        "econ": "economia",
        "cont": "contaduria",
        "med": "medicina",
        "vet": "veterinaria",
        "odont": "odontologia",
        "enferm": "enfermeria",
        "psic": "psicologia",
        "fil": "filosofia",
        "mat": "matematicas",
        "est": "estadistica",
        "quim": "quimica",
        "fis": "fisica",
        "biol": "biologia",
    }

    STOPWORDS_ES: Set[str] = {
        "matriculados",
        "matriculado",
        "matricula",
        "matriculas",
        "entre",
        "desde",
        "hasta",
        "periodo",
        "periodos",
        "semestre",
        "semestres",
        "anio",
        "anios",
        "año",
        "años",
        "cohorte",
        "cohortes",
        "de",
        "en",
        "cuantos",
        "cuantas",
        "cual",
        "cuales",
        "es",
        "son",
        "fue",
        "fueron",
        "estudiantes",
        "estudiante",
        "alumnos",
        "alumno",
        "total",
        "por",
        "del",
        "la",
        "los",
        "las",
        "el",
        "un",
        "una",
        "unos",
        "unas",
        "activos",
        "activo",
        "graduados",
        "graduado",
        "egresados",
        "egresado",
        "egresadas",
        "egresada",
        "mujeres",
        "mujer",
        "hombres",
        "hombre",
        "femenino",
        "masculino",
        "genero",
        "generos",
        "sexo",
        "numero",
        "numeros",
        "cantidad",
        "cantidades",
        "conteo",
        "conteos",
        "cuanto",
        "cuantos",
        "cuanta",
        "cuantas",
        "admitidos",
        "admitido",
        "admitidas",
        "admitida",
        "convocatoria",
        "convocatorias",
        "admision",
        "admisiones",
        "promedio",
        "papa",
        "semestre",
        "periodo",
        "vigencia",
        "cohorte",
        "carrera",
        "carreras",
        "programa",
        "programas",
        "curriculares",
        "curricular",
        "facultad",
        "facultades",
        "sede",
        "sedes",
        "uab",
        "unidad",
        "unidades",
        "academica",
        "academicas",
        "basica",
        "basicas",
        "asignatura",
        "asignaturas",
        "materia",
        "materias",
        "universidad",
        "nacional",
        "colombia",
        "unal",
        "hubo",
        "hay",
        "existen",
        "existe",
        "tienen",
        "tiene",
        "registrados",
        "registradas",
        "sin",
        "con",
        "para",
        "a",
        "al",
        "y",
        "e",
        "o",
        "u",
        "que",
        "se",
        "su",
        "sus",
        "como",
        "mas",
        "menos",
        "mayor",
        "menor",
        "ordenados",
        "ordenadas",
        "mostrar",
        "mostrando",
        "nombre",
        "cada",
        "todos",
        "todas",
        "haber",
        "cancelado",
        "pertenecen",
        "corresponden",
        "asociadas",
        "asociados",
        "nivel",
        "pregrado",
        "posgrado",
        "bloqueo",
        "bloqueos",
        "eventos",
        "causal",
        "reserva",
        "cupo",
        "peama",
        "paes",
        "paet",
        "modalidad",
        "subtipo",
        "subacceso",
        "tipo",
        "historias",
        "historia",
        "egreso",
        "tabla",
        "columna",
        "igual",
        "directamente",
        "uniendo",
        "ultimos",
        "ultimo",
        "ultimas",
        "ultima",
        "toda",
        "todo",
        "desagregado",
        "desagregada",
        "desagregados",
        "desagregadas",
        "lista",
        "listas",
        "listado",
        "listados",
        "listar",
        "detalle",
        "detalles",
        "registro",
        "registros",
        "muestra",
        "muestrame",
        "muéstrame",
        "dame",
        "ver",
        "obtener",
        "traer",
        "trae",
        "reprobadas",
        "reprobada",
        "reprobados",
        "reprobado",
        "reprobar",
        "reprobaron",
        "reprobacion",
        "reprobaciones",
        "perdidas",
        "perdida",
        "perdidos",
        "perdido",
        "perder",
        "perdieron",
        "aprobadas",
        "aprobada",
        "aprobados",
        "aprobado",
        "aprobar",
        "aprobaron",
        "aprobacion",
        "aprobaciones",
        "canceladas",
        "cancelada",
        "cancelados",
        "cancelado",
        "cancelar",
        "cancelaron",
        "cancelacion",
        "cancelaciones",
        "inscritas",
        "inscrita",
        "inscritos",
        "inscrito",
        "inscribir",
        "inscribieron",
        "inscripcion",
        "inscripciones",
        "cursadas",
        "cursada",
        "cursados",
        "cursado",
        "cursar",
        "cursaron",
        "vistas",
        "vista",
        "vistos",
        "visto",
        "calificacion",
        "calificaciones",
        "nota",
        "notas",
    }

    SEDE_TOKENS: Dict[str, str] = {
        "bogota": "Sede Bogotá",
        "medellin": "Sede Medellín",
        "manizales": "Sede Manizales",
        "palmira": "Sede Palmira",
        "orinoquia": "Sede Orinoquía",
        "arauca": "Sede Orinoquía",
        "amazonia": "Sede Amazonía",
        "leticia": "Sede Amazonía",
        "caribe": "Sede Caribe",
        "san andres": "Sede Caribe",
        "tumaco": "Sede Tumaco",
        "paz": "Sede De La Paz",
        "valledupar": "Sede De La Paz",
    }

    POSGRADO_KEYWORDS: Set[str] = {
        "posgrado",
        "postgrado",
        "maestria",
        "doctorado",
        "especializacion",
        "especialidad",
    }

    def __init__(self, db_executor: Optional[MariaDBReadOnlyExecutor] = None) -> None:
        self.db_executor = db_executor or MariaDBReadOnlyExecutor()
        self._catalog_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._cached_latest_period: Optional[str] = None
        self.preload_all_catalogs()

    def get_latest_db_period(self, db_executor: Optional[MariaDBReadOnlyExecutor] = None) -> str:
        """
        Consulta el periodo más reciente cargado en MariaDB (cacheado en memoria).
        Ejecuta `SELECT MAX(periodo) AS max_p FROM matricula WHERE periodo REGEXP '^[0-9]{4}-[12]S$'`.
        """
        if getattr(self, "_cached_latest_period", None):
            return self._cached_latest_period

        executor = db_executor or self.db_executor
        if not executor:
            return "2026-2S"

        try:
            _, rows = executor.execute_query(
                "SELECT MAX(periodo) AS max_p FROM matricula WHERE periodo REGEXP '^[0-9]{4}-[12]S$'"
            )
            if rows and rows[0].get("max_p"):
                self._cached_latest_period = str(rows[0]["max_p"]).strip()
                return self._cached_latest_period
        except Exception:
            pass

        self._cached_latest_period = "2026-2S"
        return self._cached_latest_period

    @classmethod
    def normalize_period_expressions(cls, text: str) -> str:
        """
        Normaliza cualquier mención de periodo o cohorte semestral
        (ej. '2024-II', '2024 ii', '2024-2', '2024 2', '2024-2s', '2018 2')
        a la forma canónica oficial 'YYYY-1S' o 'YYYY-2S' (ej. '2024-2S').
        Si la mención contiene sufijo explícito 'I' (intersemestral) o 'A' (anual),
        o si el texto contiene 'intersemestral'/'anual', conserva dicho sufijo.
        """
        if not text:
            return ""

        def _repl(match: re.Match) -> str:
            year = match.group(1)
            sem_raw = match.group(2).upper()
            suffix = match.group(3).upper() if match.group(3) else ""

            sem_num = "1" if sem_raw in ("I", "1") else "2"

            if suffix in ("I", "A"):
                final_suffix = suffix
            elif "intersemestral" in text.lower():
                final_suffix = "I"
            elif "anual" in text.lower():
                final_suffix = "A"
            else:
                final_suffix = "S"

            return f"{year}-{sem_num}{final_suffix}"

        pattern = r"\b(19\d{2}|20\d{2})[\s\-]+(II|I|[12])(?:[\s\-]*([SIAIsia]))?\b"
        return re.sub(pattern, _repl, text, flags=re.IGNORECASE)

    @classmethod
    def _normalize_text(cls, text: str) -> str:
        """
        Convierte a minúsculas, elimina tildes/diacríticos mediante NFKD, limpia signos
        de puntuación y expande abreviaturas universitarias comunes.
        """
        if not text:
            return ""
        # Ignorar notas temporales añadidas por el normalizador
        text = re.sub(r"\(nota temporal:[^)]*\)", " ", text, flags=re.IGNORECASE)
        lowered = cls.normalize_period_expressions(text.lower().strip())
        # Eliminar patrones de periodo (ej. 2024-2, 2025-1S, 2018-2)
        lowered = re.sub(r"\b(19\d{2}|20\d{2})-[12][a-z]?\b", " ", lowered)
        # Normalización Unicode NFKD sin marcas diacríticas
        decomposed = unicodedata.normalize("NFKD", lowered)
        no_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        # Reemplazar puntuación por espacios
        cleaned = re.sub(r"[^a-z0-9\s]", " ", no_accents)
        raw_tokens = [tok for tok in cleaned.split() if tok]
        expanded_tokens = [cls.ABBREVIATIONS_MAP.get(tok, tok) for tok in raw_tokens]
        return " ".join(expanded_tokens)

    def detect_sede_record(self, question: str) -> Optional[Dict[str, Any]]:
        """
        Consulta dinámicamente contra MariaDB todas las sedes reales y empareja
        cualquier mención geográfica en la pregunta (por nombre o sinónimo).
        Ignora menciones de sede que forman parte de una modalidad especial PEAMA o PAET
        (ej. 'PEAMA Orinoquía' -> subacceso.subtipo_subacceso).
        """
        sedes = self._get_sedes_catalog()
        norm_q = self._normalize_text(question)
        tokens = set(norm_q.split())

        # Si la mención de sede está asociada a modalidades especiales como PEAMA o PAET,
        # no debe considerarse un filtro de la tabla sede sino una modalidad de subacceso.
        is_special_admission = bool(re.search(r"\b(peama|paet)\b", question, flags=re.IGNORECASE))

        # 1. Emparejamiento por alias geográficos (bogota, medellin, arauca, leticia, valledupar, etc.)
        for tok in tokens:
            if tok in self.SEDE_TOKENS:
                canonical = self.SEDE_TOKENS[tok]
                if is_special_admission and tok in ("orinoquia", "arauca", "amazonia", "leticia", "caribe", "tumaco"):
                    continue
                for s in sedes:
                    if s["sede"].lower() == canonical.lower():
                        return s

        # 2. Emparejamiento directo contra los nombres de la tabla sede
        for s in sedes:
            norm_s = s["_norm_name"]
            key_tokens = [t for t in norm_s.split() if t not in ("sede", "de", "la")]
            if any(t in tokens for t in key_tokens):
                if is_special_admission and any(
                    t in ("orinoquia", "arauca", "amazonia", "leticia", "caribe", "tumaco") for t in key_tokens
                ):
                    continue
                return s

        return None

    def extract_candidate_info(self, question: str) -> Tuple[List[str], Optional[str], bool]:
        """
        Extrae de la pregunta del usuario:
        - `candidate_tokens`: tokens candidatos de dominio (descartando stopwords, números y sedes).
        - `detected_sede`: nombre oficial de la sede si fue mencionada en la pregunta.
        - `mentions_posgrado`: True si el usuario solicita explícitamente un nivel de posgrado.
        """
        norm_q = self._normalize_text(question)
        tokens = norm_q.split()

        detected_sede_record = self.detect_sede_record(question) if hasattr(self, "_get_sedes_catalog") else None
        detected_sede: Optional[str] = detected_sede_record["sede"] if detected_sede_record else None

        is_special_admission = bool(re.search(r"\b(peama|paet)\b", question, flags=re.IGNORECASE))
        if not detected_sede and not is_special_admission:
            for tok in tokens:
                if tok in self.SEDE_TOKENS:
                    detected_sede = self.SEDE_TOKENS[tok]
                    break

        mentions_posgrado = any(tok in self.POSGRADO_KEYWORDS for tok in tokens)

        candidate_tokens: List[str] = []
        for tok in tokens:
            if len(tok) <= 2 or tok.isdigit() or re.match(r"^(19|20)\d{2}", tok):
                continue
            if tok in self.STOPWORDS_ES or tok in self.SEDE_TOKENS:
                continue
            if detected_sede_record and tok in detected_sede_record["_norm_name"].split():
                continue
            candidate_tokens.append(tok)

        return candidate_tokens, detected_sede, mentions_posgrado

    @staticmethod
    def _char_similarity(a: str, b: str) -> float:
        """Similitud de Levenshtein normalizada [0..100] entre dos cadenas."""
        if not a or not b:
            return 0.0
        if HAS_RAPIDFUZZ and rf_fuzz is not None:
            return float(rf_fuzz.ratio(a, b))
        return float(SequenceMatcher(None, a, b).ratio() * 100.0)

    @classmethod
    def _compute_fuzzy_score(cls, query_tokens: List[str], target_norm: str) -> float:
        """
        Calcula un puntaje híbrido [0..100] que combina:
        1. Cobertura difusa de cada token de consulta sobre los tokens del nombre oficial
           (tolerante a errores tipográficos como 'sitemas' -> 'sistemas').
        2. `token_set_ratio` de RapidFuzz (o SequenceMatcher) sobre la frase completa.
        3. Penalización suave por tokens extra para preferir el nombre más específico
           (ej. 'Ingeniería de Sistemas y Computación' sobre 'Maestría en ... Sistemas').
        """
        if not query_tokens or not target_norm:
            return 0.0

        target_tokens = [
            t for t in target_norm.split() if len(t) > 2 and t not in ("del", "las", "los", "para", "con", "por")
        ]
        if not target_tokens:
            return 0.0

        # 1. Para cada token de la consulta, buscar el token más parecido en el target
        token_scores: List[float] = []
        for qtok in query_tokens:
            best_tok_sim = max(cls._char_similarity(qtok, ttok) for ttok in target_tokens)
            token_scores.append(best_tok_sim)

        avg_token_coverage = sum(token_scores) / len(token_scores)
        min_token_sim = min(token_scores)

        # Si algún token de la consulta no se parece en absoluto (< 68%) al candidato, penalizar fuerte
        if min_token_sim < 68.0:
            return avg_token_coverage * 0.5

        query_phrase = " ".join(query_tokens)
        if HAS_RAPIDFUZZ and rf_fuzz is not None:
            tset_score = float(rf_fuzz.token_set_ratio(query_phrase, target_norm))
            wratio_score = float(rf_fuzz.WRatio(query_phrase, target_norm)) if hasattr(rf_fuzz, "WRatio") else tset_score
            if hasattr(rf_fuzz, "partial_token_set_ratio"):
                partial_score = float(rf_fuzz.partial_token_set_ratio(query_phrase, target_norm))
            elif hasattr(rf_fuzz, "partial_ratio"):
                partial_score = float(rf_fuzz.partial_ratio(query_phrase, target_norm))
            else:
                partial_score = tset_score
            hybrid_ratio = max(tset_score, wratio_score, (0.4 * tset_score) + (0.6 * partial_score))
        else:
            hybrid_ratio = float(SequenceMatcher(None, query_phrase, target_norm).ratio() * 100.0)

        # Si la cobertura de tokens de consulta es muy alta (>= 90%) o partial_score es 100%,
        # la penalización por tokens extra debe ser mínima para facultades compuestas
        extra_tokens = max(0, len(target_tokens) - len(query_tokens))
        if avg_token_coverage >= 90.0:
            specificity_penalty = min(6.0, extra_tokens * 1.0)
        else:
            specificity_penalty = min(12.0, extra_tokens * 2.5)

        combined = (0.55 * avg_token_coverage) + (0.45 * hybrid_ratio) - specificity_penalty
        return round(max(0.0, min(100.0, combined)), 1)

    def _get_sedes_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de la tabla `sede` desde MariaDB."""
        if "sede" not in self._catalog_cache:
            sql = "SELECT id, cod_sede, sede FROM sede ORDER BY id;"
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("sede", "")))
            self._catalog_cache["sede"] = rows
        return self._catalog_cache["sede"]

    def _get_programas_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `programa` unido con `nivel`, `facultad` y `sede`."""
        if "programa" not in self._catalog_cache:
            sql = """
                SELECT
                    p.id,
                    p.cod_programa,
                    p.programa,
                    p.activo,
                    p.nivel_id,
                    p.facultad_id,
                    COALESCE(n.nivel, 'Sin nivel') AS nivel,
                    COALESCE(n.tipo_nivel, 'Sin tipo') AS tipo_nivel,
                    COALESCE(f.facultad, 'Sin facultad') AS facultad,
                    COALESCE(s.sede, 'Sin sede') AS sede
                FROM programa AS p
                LEFT JOIN nivel AS n ON p.nivel_id = n.id
                LEFT JOIN facultad AS f ON p.facultad_id = f.id
                LEFT JOIN sede AS s ON f.sede_id = s.id
                WHERE p.activo = 1
                ORDER BY p.id;
            """
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("programa", "")))
            self._catalog_cache["programa"] = rows
        return self._catalog_cache["programa"]

    def _get_facultades_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `facultad` unido con `sede`."""
        if "facultad" not in self._catalog_cache:
            sql = """
                SELECT
                    f.id,
                    f.facultad,
                    f.sede_id,
                    COALESCE(s.sede, 'Sin sede') AS sede
                FROM facultad AS f
                LEFT JOIN sede AS s ON f.sede_id = s.id
                ORDER BY f.id;
            """
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("facultad", "")))
            self._catalog_cache["facultad"] = rows
        return self._catalog_cache["facultad"]

    def _get_uabs_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `uab` unido con `facultad` y `sede`."""
        if "uab" not in self._catalog_cache:
            sql = """
                SELECT
                    u.id,
                    u.cod_uab,
                    u.uab,
                    COALESCE(f.facultad, 'Sin facultad') AS facultad,
                    COALESCE(s.sede, 'Sin sede') AS sede
                FROM uab AS u
                LEFT JOIN facultad AS f ON u.facultad_id = f.id
                LEFT JOIN sede AS s ON f.sede_id = s.id
                ORDER BY u.id;
            """
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("uab", "")))
            self._catalog_cache["uab"] = rows
        return self._catalog_cache["uab"]

    def _get_acceso_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de la tabla `acceso` unida con `tipo_acceso`."""
        if "acceso" not in self._catalog_cache:
            sql = """
                SELECT a.id, a.acceso, a.tipo_acceso_id, COALESCE(ta.tipo_acceso, '') AS tipo_acceso
                FROM acceso AS a
                LEFT JOIN tipo_acceso AS ta ON a.tipo_acceso_id = ta.id
                ORDER BY a.id;
            """
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("acceso", "")))
                r["_norm_tipo"] = self._normalize_text(str(r.get("tipo_acceso", "")))
            self._catalog_cache["acceso"] = rows
        return self._catalog_cache["acceso"]

    def _get_tipo_acceso_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `tipo_acceso`."""
        if "tipo_acceso" not in self._catalog_cache:
            sql = "SELECT id, tipo_acceso FROM tipo_acceso ORDER BY id;"
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("tipo_acceso", "")))
            self._catalog_cache["tipo_acceso"] = rows
        return self._catalog_cache["tipo_acceso"]

    def _get_tipo_subacceso_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `tipo_subacceso`."""
        if "tipo_subacceso" not in self._catalog_cache:
            sql = "SELECT id, tipo_subacceso FROM tipo_subacceso ORDER BY id;"
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("tipo_subacceso", "")))
            self._catalog_cache["tipo_subacceso"] = rows
        return self._catalog_cache["tipo_subacceso"]

    def _get_subacceso_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `subacceso` unido con `tipo_subacceso`."""
        if "subacceso" not in self._catalog_cache:
            sql = """
                SELECT sa.id, sa.subacceso, sa.subtipo_subacceso, sa.tipo_subacceso_id,
                       COALESCE(tsa.tipo_subacceso, '') AS tipo_subacceso
                FROM subacceso AS sa
                LEFT JOIN tipo_subacceso AS tsa ON sa.tipo_subacceso_id = tsa.id
                ORDER BY sa.id;
            """
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("subacceso", "")))
                r["_norm_subtipo"] = self._normalize_text(str(r.get("subtipo_subacceso", "")))
            self._catalog_cache["subacceso"] = rows
        return self._catalog_cache["subacceso"]

    def _get_tipo_bloqueo_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `tipo_bloqueo`."""
        if "tipo_bloqueo" not in self._catalog_cache:
            sql = "SELECT id, bloqueo FROM tipo_bloqueo ORDER BY id;"
            _, rows = self.db_executor.execute_query(sql)
            for r in rows:
                r["_norm_name"] = self._normalize_text(str(r.get("bloqueo", "")))
            self._catalog_cache["tipo_bloqueo"] = rows
        return self._catalog_cache["tipo_bloqueo"]

    def preload_all_catalogs(self) -> None:
        """Carga en memoria todos los catálogos maestros y de acceso desde MariaDB."""
        try:
            self._get_sedes_catalog()
            self._get_programas_catalog()
            self._get_facultades_catalog()
            self._get_uabs_catalog()
            self._get_acceso_catalog()
            self._get_tipo_acceso_catalog()
            self._get_tipo_subacceso_catalog()
            self._get_subacceso_catalog()
            self._get_tipo_bloqueo_catalog()
        except Exception:
            pass

    def probe_access_entities(
        self, question: str
    ) -> Tuple[List[str], List[str], Set[str], Set[str]]:
        """
        Sondea incondicionalmente los catálogos de vías de ingreso y subaccesos:
        `acceso`, `tipo_acceso`, `tipo_subacceso`, `subacceso`, `tipo_bloqueo`.
        Retorna:
          (section_lines, matches_list, detected_tables, matched_tokens)
        """
        norm_q = self._normalize_text(question)
        tokens = set(norm_q.split())

        section_lines: List[str] = []
        matches_list: List[str] = []
        detected_tables: Set[str] = set()
        matched_tokens: Set[str] = set()

        # 1. Catálogo `acceso` y `tipo_acceso` (traslados, convenios, visitante, doble titulación)
        accesos = self._get_acceso_catalog()
        matched_acc: List[Dict[str, Any]] = []
        for a in accesos:
            a_norm = a["_norm_name"]
            a_tipo_norm = a.get("_norm_tipo", "")
            acc_tokens = set(a_norm.split() + a_tipo_norm.split())
            common = tokens.intersection(acc_tokens) - {"de", "la", "el", "en", "a", "por", "un", "una", "del"}
            if ("traslado" in tokens or "traslados" in tokens) and "traslado" in a_norm:
                matched_acc.append(a)
                matched_tokens.update({"traslado", "traslados"})
            elif "visitante" in tokens and "visitante" in a_norm:
                matched_acc.append(a)
                matched_tokens.add("visitante")
            elif "convenio" in tokens and "convenio" in a_norm:
                matched_acc.append(a)
                matched_tokens.add("convenio")
            elif ("doble" in tokens or "titulacion" in tokens) and "doble" in a_norm:
                matched_acc.append(a)
                matched_tokens.update({"doble", "titulacion"})
            elif common and any(len(c) > 4 for c in common):
                matched_acc.append(a)
                matched_tokens.update(common)

        if matched_acc:
            detected_tables.add("acceso")
            lines = ["-- Catálogo `acceso` (modalidades de ingreso / traslado encontradas en MariaDB):"]
            for a in matched_acc:
                lines.append(
                    f"--   id={a['id']}, acceso='{a['acceso']}', tipo_acceso='{a['tipo_acceso']}'"
                )
                matches_list.append(
                    f"acceso: {a['acceso']} (id={a['id']}, tipo_acceso='{a['tipo_acceso']}')"
                )
            lines.append(
                "-- NOTA DE ORTOGONALIDAD: 'Traslado' es una vía de acceso en la tabla `acceso` (`ha.acceso_id = 3` o `a.id IN (3, 5)`). "
                "NUNCA combines el nombre del programa curricular dentro de `acceso` o `subacceso`. "
                "Filtra el programa curricular exclusivamente con `p.id` o `p.programa`."
            )
            section_lines.append("\n".join(lines))

        # 2. Catálogo `tipo_subacceso` y `subacceso` (PAES, PEAMA, PAET, Regular)
        is_paes = any(t in tokens for t in ("paes", "indigenas", "municipios"))
        is_peama = "peama" in tokens
        is_paet = "paet" in tokens
        is_regular = "regular" in tokens

        subaccesos = self._get_subacceso_catalog()
        matched_sa: List[Dict[str, Any]] = []
        if is_peama:
            matched_tokens.add("peama")
            detected_tables.update({"subacceso", "tipo_subacceso"})
            for sa in subaccesos:
                if "peama" in sa["_norm_name"] or "peama" in sa.get("_norm_subtipo", ""):
                    matched_sa.append(sa)
        elif is_paes:
            matched_tokens.add("paes")
            detected_tables.update({"subacceso", "tipo_subacceso"})
            for sa in subaccesos:
                if "paes" in sa["_norm_name"] or "paes" in sa.get("_norm_subtipo", ""):
                    matched_sa.append(sa)
        elif is_paet:
            matched_tokens.add("paet")
            detected_tables.update({"subacceso", "tipo_subacceso"})
            for sa in subaccesos:
                if "paet" in sa["_norm_name"] or "paet" in sa.get("_norm_subtipo", ""):
                    matched_sa.append(sa)
        elif is_regular:
            matched_tokens.add("regular")
            detected_tables.update({"subacceso", "tipo_subacceso"})
            for sa in subaccesos:
                if "regular" in sa["_norm_name"]:
                    matched_sa.append(sa)

        if matched_sa:
            lines = ["-- Catálogo `subacceso` (modalidades específicas de admisión en MariaDB):"]
            for sa in matched_sa[:6]:
                lines.append(
                    f"--   id={sa['id']}, subacceso='{sa['subacceso']}', "
                    f"subtipo_subacceso='{sa['subtipo_subacceso']}', tipo_subacceso='{sa['tipo_subacceso']}'"
                )
                matches_list.append(
                    f"subacceso: {sa['subtipo_subacceso']} (id={sa['id']})"
                )
            lines.append(
                "-- NOTA DE ORTOGONALIDAD: Filtra la modalidad especial en `sa.id` o `sa.subtipo_subacceso` "
                "y el programa curricular en `p.id` o `p.programa`. NUNCA unas ambos textos en un solo filtro."
            )
            section_lines.append("\n".join(lines))

        # 3. Catálogo `tipo_bloqueo` (si la consulta menciona bloqueo, causal o reserva)
        if any(t in tokens for t in ("bloqueo", "bloqueos", "causal", "reserva", "cupo", "aplazamiento")):
            tipo_bloqueos = self._get_tipo_bloqueo_catalog()
            matched_tb: List[Dict[str, Any]] = []
            for tb in tipo_bloqueos:
                tb_tokens = set(tb["_norm_name"].split())
                if "reserva" in tokens and "cupo" in tokens and "reserva" in tb_tokens:
                    matched_tb.append(tb)
                elif "aplazamiento" in tokens and "aplazamiento" in tb_tokens:
                    matched_tb.append(tb)
            if matched_tb:
                detected_tables.add("tipo_bloqueo")
                lines = ["-- Catálogo `tipo_bloqueo` (causales oficiales en MariaDB):"]
                for tb in matched_tb:
                    lines.append(f"--   id={tb['id']}, bloqueo='{tb['bloqueo']}'")
                    matches_list.append(f"tipo_bloqueo: {tb['bloqueo']} (id={tb['id']})")
                section_lines.append("\n".join(lines))

        return section_lines, matches_list, detected_tables, matched_tokens

    def probe_entities_with_details(
        self,
        question: str,
        retrieved_tables: List[str],
        skip_clarification: bool = False,
    ) -> Tuple[str, List[str], Optional[ClarificationPayload], Set[str]]:
        """
        Ejecuta el sondeo difuso sobre los catálogos presentes en `retrieved_tables`
        y los catálogos maestros y de acceso incondicionales, retornando:
        1. Bloque formateado de comentarios SQL para inyectar en el prompt del SLM.
        2. Lista textual de coincidencias encontradas para auditoría.
        3. ClarificationPayload si se detectan múltiples opciones ambiguas sin especificar sede/nivel.
        4. Conjunto de nombres de tablas de catálogos donde se detectaron coincidencias.
        """
        # Sondeo incondicional de vías de ingreso, modalidades y subaccesos
        access_lines, access_matches, access_tables, access_tokens = self.probe_access_entities(question)
        detected_tables: Set[str] = set(access_tables)

        detected_sede_record = self.detect_sede_record(question)
        detected_sede = detected_sede_record["sede"] if detected_sede_record else None
        candidate_tokens, _, mentions_posgrado = self.extract_candidate_info(question)

        if not candidate_tokens and not detected_sede_record and not access_lines:
            return "", [], None, set()

        tables_set = set(retrieved_tables)
        sections: List[str] = []
        matches_list: List[str] = []
        clarification_payload: Optional[ClarificationPayload] = None

        norm_q = self._normalize_text(question)
        mentions_pregrado = "pregrado" in norm_q.split()
        user_specified_level = mentions_pregrado or mentions_posgrado
        is_facultad_intent = "facultad" in question.lower()

        # 0a. Inyección de modalidades de acceso y subacceso encontradas en MariaDB
        if access_lines:
            sections.extend(access_lines)
            matches_list.extend(access_matches)

        # 0b. Inyección obligatoria y vinculante de Sede Real de MariaDB
        if detected_sede_record:
            detected_tables.add("sede")
            s_lines = [
                "-- Catálogo `sede` (coincidencia oficial de la pregunta):",
                f"--   id={detected_sede_record['id']}, cod_sede={detected_sede_record['cod_sede']}, sede='{detected_sede_record['sede']}'"
            ]
            sections.append("\n".join(s_lines))
            matches_list.append(
                f"sede: {detected_sede_record['sede']} (id={detected_sede_record['id']}, cod_sede={detected_sede_record['cod_sede']})"
            )

        program_tokens = [tok for tok in candidate_tokens if tok not in access_tokens]

        # 1. Sondeo incondicional en `programa` (umbral >= 70.0, Top-5)
        top_progs: List[Tuple[float, float, Dict[str, Any]]] = []
        if bool(candidate_tokens):
            programas = self._get_programas_catalog()
            scored_progs: List[Tuple[float, float, Dict[str, Any]]] = []

            # Generar n-gramas (1..3) para detectar programas de una o varias palabras (ej. 'Música')
            tokens_to_scan = program_tokens if program_tokens else candidate_tokens
            ngrams = []
            n_tok = len(tokens_to_scan)
            for n in range(1, min(4, n_tok + 1)):
                for i in range(n_tok - n + 1):
                    ngrams.append(tokens_to_scan[i : i + n])

            for p in programas:
                s1 = self._compute_fuzzy_score(candidate_tokens, p["_norm_name"])
                s2 = self._compute_fuzzy_score(program_tokens, p["_norm_name"]) if program_tokens else 0.0
                s3 = max(
                    (self._compute_fuzzy_score(ng, p["_norm_name"]) * (len(ng) / n_tok) for ng in ngrams),
                    default=0.0,
                ) if n_tok > 1 else max((self._compute_fuzzy_score(ng, p["_norm_name"]) for ng in ngrams), default=0.0)
                base_score = max(s1, s2, s3)
                if base_score >= 70.0:
                    # Ordenamiento secundario: priorizar fuertemente coincidencia de sede real y Pregrado por defecto
                    rank_boost = base_score
                    norm_words = p["_norm_name"].split()
                    tokens_eval = program_tokens if program_tokens else candidate_tokens
                    if all(tok in norm_words for tok in tokens_eval):
                        rank_boost += 30.0
                    if detected_sede and p.get("sede") == detected_sede:
                        rank_boost += 25.0
                    elif detected_sede and p.get("sede") != detected_sede:
                        rank_boost -= 20.0
                    if not mentions_posgrado and p.get("nivel") == "Pregrado":
                        rank_boost += 8.0
                    scored_progs.append((rank_boost, base_score, p))

            scored_progs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_progs = scored_progs[:5]
            if top_progs:
                detected_tables.add("programa")
                lines = ["-- Catálogo `programa` (coincidencias cercanas):"]
                for _, sim_score, p in top_progs:
                    lines.append(
                        f"--   id='{p['id']}', programa='{p['programa']}', "
                        f"nivel='{p['nivel']}', tipo_nivel='{p['tipo_nivel']}', "
                        f"facultad='{p['facultad']}', sede='{p['sede']}' (similitud: {sim_score:.0f}%)"
                    )
                    matches_list.append(
                        f"programa: {p['programa']} (id='{p['id']}', nivel='{p['nivel']}', sede='{p['sede']}', sim={sim_score:.0f}%)"
                    )
                if not detected_sede:
                    lines.append(
                        "-- REGLA DE NO-ASUNCIÓN GEOGRÁFICA: El usuario NO mencionó ninguna sede en su pregunta. "
                        "NO agregues filtros de sede (ni `s.id` ni `s.sede`). Filtra únicamente por `p.id` o `p.programa`."
                    )
                sections.append("\n".join(lines))

        # Detección de ambigüedad interactiva para `programa`
        if not skip_clarification:
            clarification_payload = self.detect_ambiguities(
                question, retrieved_tables, access_tokens=access_tokens
            )

        # 2. Sondeo incondicional en `facultad` (umbral >= 72.0, Top-5)
        if bool(candidate_tokens):
            facultades = self._get_facultades_catalog()
            scored_facs: List[Tuple[float, float, Dict[str, Any]]] = []
            for f in facultades:
                s1 = self._compute_fuzzy_score(candidate_tokens, f["_norm_name"])
                s2 = self._compute_fuzzy_score(program_tokens, f["_norm_name"]) if program_tokens else 0.0
                base_score = max(s1, s2)
                if base_score >= 72.0:
                    rank_boost = base_score + (
                        12.0 if detected_sede and f.get("sede") == detected_sede else 0.0
                    )
                    scored_facs.append((rank_boost, base_score, f))
            scored_facs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_facs = scored_facs[:5]
            if top_facs:
                detected_tables.add("facultad")
                lines = ["-- Catálogo `facultad` (coincidencias cercanas):"]
                for _, sim_score, f in top_facs:
                    lines.append(
                        f"--   id={f['id']}, facultad='{f['facultad']}', "
                        f"sede='{f['sede']}' (similitud: {sim_score:.0f}%)"
                    )
                    matches_list.append(
                        f"facultad: {f['facultad']} (id={f['id']}, sede='{f['sede']}', sim={sim_score:.0f}%)"
                    )
                sections.append("\n".join(lines))

        # 3. Sondeo en `uab` (umbral >= 72.0, Top-5)
        if "uab" in tables_set:
            uabs = self._get_uabs_catalog()
            scored_uabs: List[Tuple[float, float, Dict[str, Any]]] = []
            for u in uabs:
                base_score = self._compute_fuzzy_score(candidate_tokens, u["_norm_name"])
                if base_score >= 72.0:
                    rank_boost = base_score + (
                        12.0 if detected_sede and u.get("sede") == detected_sede else 0.0
                    )
                    scored_uabs.append((rank_boost, base_score, u))
            scored_uabs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_uabs = scored_uabs[:5]
            if top_uabs:
                detected_tables.add("uab")
                lines = ["-- Catálogo `uab` (coincidencias cercanas):"]
                for _, sim_score, u in top_uabs:
                    lines.append(
                        f"--   id='{u['id']}', cod_uab='{u['cod_uab']}', uab='{u['uab']}', "
                        f"facultad='{u['facultad']}', sede='{u['sede']}' (similitud: {sim_score:.0f}%)"
                    )
                    matches_list.append(
                        f"uab: {u['uab']} (cod_uab='{u['cod_uab']}', sede='{u['sede']}', sim={sim_score:.0f}%)"
                    )
                sections.append("\n".join(lines))

        # 4. Sondeo en `asignatura` (filtrado previo por raíz en SQL + ranking difuso Top-5)
        if "asignatura" in tables_set and candidate_tokens:
            root_prefix = candidate_tokens[0][:4]
            if len(root_prefix) >= 3 and root_prefix.isalnum():
                sql_asig = f"""
                    SELECT id, nombre, creditos, cod_uab
                    FROM asignatura
                    WHERE nombre LIKE '%{root_prefix}%'
                    LIMIT 200;
                """
                try:
                    _, asig_rows = self.db_executor.execute_query(sql_asig)
                    scored_asigs: List[Tuple[float, Dict[str, Any]]] = []
                    for a in asig_rows:
                        norm_a = self._normalize_text(str(a.get("nombre", "")))
                        score = self._compute_fuzzy_score(candidate_tokens, norm_a)
                        if score >= 72.0:
                            scored_asigs.append((score, a))
                    scored_asigs.sort(key=lambda x: x[0], reverse=True)
                    top_asigs = scored_asigs[:5]
                    if top_asigs:
                        detected_tables.add("asignatura")
                        lines = ["-- Catálogo `asignatura` (coincidencias cercanas):"]
                        for sim_score, a in top_asigs:
                            lines.append(
                                f"--   id='{a['id']}', nombre='{a['nombre']}', "
                                f"creditos={a['creditos']}, cod_uab='{a['cod_uab']}' (similitud: {sim_score:.0f}%)"
                            )
                            matches_list.append(
                                f"asignatura: {a['nombre']} (id='{a['id']}', creditos={a['creditos']}, sim={sim_score:.0f}%)"
                            )
                        sections.append("\n".join(lines))
                except Exception:
                    pass

        prompt_block = ""
        if sections:
            header = "-- VALORES REALES ENCONTRADOS EN LA BASE DE DATOS (FILTRAR POR ESTOS IDs EXACTOS):"
            prompt_block = header + "\n" + "\n".join(sections)

        return prompt_block, matches_list, clarification_payload, detected_tables

    def detect_temporal_ambiguities(self, question: str) -> Optional[ClarificationPayload]:
        """
        Detecta expresiones temporales relativas ('últimos N años', 'último año', 'periodo actual', 'actualmente')
        y evalúa si existe discrepancia entre la ventana del año calendario del sistema (datetime.now().year)
        y la ventana del último año consolidado en MariaDB (latest_year).
        Si ambos rangos difieren, retorna un ClarificationPayload con opciones explícitas reformuladas.
        """
        if not question:
            return None

        # Patrones de expresiones relativas
        match_n_years = re.search(r"\b(?:en\s+)?(?:los\s+)?[uú]ltimos?\s+(\d+)\s+a[ñn]os?\b", question, re.IGNORECASE)
        match_one_year = re.search(r"\b(?:en\s+)?(?:el\s+)?[uú]ltimo\s+a[ñn]o\b", question, re.IGNORECASE)
        match_current = re.search(r"\b(?:en\s+el\s+)?periodo\s+actual\b|\ba[ñn]o\s+actual\b|\bactualmente\b", question, re.IGNORECASE)

        if not (match_n_years or match_one_year or match_current):
            return None

        current_cal_year = datetime.now().year
        latest_db_period = self.get_latest_db_period()
        latest_db_year = (
            int(latest_db_period[:4])
            if len(latest_db_period) >= 4 and latest_db_period[:4].isdigit()
            else current_cal_year
        )

        # En el dominio institucional, si el año más reciente de la BD coincide con el año en curso
        # del sistema (ej. 2026), el último año consolidado cerrado es el año anterior (2025).
        latest_consolidated_year = (latest_db_year - 1) if latest_db_year >= current_cal_year else latest_db_year

        options: List[ClarificationOption] = []
        clean_q = question.strip().rstrip("?¿. \n")

        if match_n_years:
            n = int(match_n_years.group(1))
            db_end_year = latest_consolidated_year
            db_start_year = db_end_year - n + 1
            cal_end_year = current_cal_year
            cal_start_year = cal_end_year - n + 1

            if (db_start_year, db_end_year) != (cal_start_year, cal_end_year):
                rephrased_db = question[:match_n_years.start()] + f"entre {db_start_year} y {db_end_year}" + question[match_n_years.end():]
                rephrased_cal = question[:match_n_years.start()] + f"entre {cal_start_year} y {cal_end_year}" + question[match_n_years.end():]
                rephrased_db = re.sub(r"\s+", " ", rephrased_db).strip()
                rephrased_cal = re.sub(r"\s+", " ", rephrased_cal).strip()

                options.append(
                    ClarificationOption(
                        label=f"Años consolidados en base de datos ({db_start_year} a {db_end_year})",
                        code=f"{db_start_year}-{db_end_year}",
                        entity_id=f"{db_start_year}-{db_end_year}",
                        entity_type="temporal",
                        entity_name=f"{db_start_year}-{db_end_year}",
                        is_none_of_above=False,
                        rephrased_question=rephrased_db,
                    )
                )
                options.append(
                    ClarificationOption(
                        label=f"Años calendario del sistema ({cal_start_year} a {cal_end_year})",
                        code=f"{cal_start_year}-{cal_end_year}",
                        entity_id=f"{cal_start_year}-{cal_end_year}",
                        entity_type="temporal",
                        entity_name=f"{cal_start_year}-{cal_end_year}",
                        is_none_of_above=False,
                        rephrased_question=rephrased_cal,
                    )
                )
        elif match_one_year:
            db_year = latest_consolidated_year
            cal_year = current_cal_year
            if db_year != cal_year:
                rephrased_db = question[:match_one_year.start()] + f"en {db_year}" + question[match_one_year.end():]
                rephrased_cal = question[:match_one_year.start()] + f"en {cal_year}" + question[match_one_year.end():]
                rephrased_db = re.sub(r"\s+", " ", rephrased_db).strip()
                rephrased_cal = re.sub(r"\s+", " ", rephrased_cal).strip()

                options.append(
                    ClarificationOption(
                        label=f"Último año consolidado en base de datos ({db_year})",
                        code=str(db_year),
                        entity_id=str(db_year),
                        entity_type="temporal",
                        entity_name=str(db_year),
                        is_none_of_above=False,
                        rephrased_question=rephrased_db,
                    )
                )
                options.append(
                    ClarificationOption(
                        label=f"Año calendario del sistema ({cal_year})",
                        code=str(cal_year),
                        entity_id=str(cal_year),
                        entity_type="temporal",
                        entity_name=str(cal_year),
                        is_none_of_above=False,
                        rephrased_question=rephrased_cal,
                    )
                )
        elif match_current:
            db_period = latest_db_period
            prev_consolidated = f"{latest_consolidated_year}-2S"
            rephrased_latest = question[:match_current.start()] + f"en el periodo {db_period}" + question[match_current.end():]
            rephrased_prev = question[:match_current.start()] + f"en el periodo {prev_consolidated}" + question[match_current.end():]
            rephrased_latest = re.sub(r"\s+", " ", rephrased_latest).strip()
            rephrased_prev = re.sub(r"\s+", " ", rephrased_prev).strip()

            options.append(
                ClarificationOption(
                    label=f"Periodo más reciente en base de datos ({db_period})",
                    code=db_period,
                    entity_id=db_period,
                    entity_type="temporal",
                    entity_name=db_period,
                    is_none_of_above=False,
                    rephrased_question=rephrased_latest,
                )
            )
            options.append(
                ClarificationOption(
                    label=f"Último periodo consolidado ({prev_consolidated})",
                    code=prev_consolidated,
                    entity_id=prev_consolidated,
                    entity_type="temporal",
                    entity_name=prev_consolidated,
                    is_none_of_above=False,
                    rephrased_question=rephrased_prev,
                )
            )

        if len(options) >= 2:
            options.append(
                ClarificationOption(
                    label="Ninguna de las anteriores",
                    code=None,
                    entity_id=None,
                    entity_type="none",
                    entity_name=None,
                    is_none_of_above=True,
                    rephrased_question=f"{clean_q} (sin filtro temporal específico)",
                )
            )
            return ClarificationPayload(
                message="Tu consulta hace referencia a una ventana temporal relativa. ¿Qué rango de años deseas consultar?",
                entity_type="temporal",
                original_question=question,
                options=options,
            )

        return None

    def detect_ambiguities(
        self,
        question: str,
        retrieved_tables: Optional[List[str]] = None,
        access_tokens: Optional[Set[str]] = None,
    ) -> Optional[ClarificationPayload]:
        """
        Evalúa si la consulta presenta ambigüedad de programas curriculares en la base de datos:
        - Si el usuario menciona un programa (ej. 'nutricion') y existen múltiples programas
          o niveles distintos (ej. Pregrado Nutrición Y Dietética vs Especialización/Maestría),
          retorna un ClarificationPayload con las opciones clicables.
        - Si existe exactamente 1 programa único en toda la base de datos coincidente con la consulta
          (ej. 'nutricion y dietetica'), retorna None (inyectando su ID directamente sin necesidad de preguntar).
        """
        # 1. Detección temprana de ambigüedad temporal relativa
        temporal_clarif = self.detect_temporal_ambiguities(question)
        if temporal_clarif is not None:
            return temporal_clarif
        detected_sede_record = self.detect_sede_record(question)
        detected_sede = detected_sede_record["sede"] if detected_sede_record else None
        candidate_tokens, _, mentions_posgrado = self.extract_candidate_info(question)
        if not candidate_tokens:
            return None

        if access_tokens:
            prog_tokens = [tok for tok in candidate_tokens if tok not in access_tokens]
            if prog_tokens:
                candidate_tokens = prog_tokens

        norm_q = self._normalize_text(question)
        mentions_pregrado = "pregrado" in norm_q.split()
        user_specified_level = mentions_pregrado or mentions_posgrado
        is_facultad_intent = "facultad" in question.lower()

        if is_facultad_intent:
            facultades = self._get_facultades_catalog()
            scored_facs: List[Tuple[float, float, Dict[str, Any]]] = []
            for f in facultades:
                base_score = self._compute_fuzzy_score(candidate_tokens, f["_norm_name"])
                if base_score >= 72.0:
                    rank_boost = base_score + (
                        12.0 if detected_sede and f.get("sede") == detected_sede else 0.0
                    )
                    scored_facs.append((rank_boost, base_score, f))
            scored_facs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            candidate_facs = [
                f for _, s, f in scored_facs[:5]
                if s >= 75.0 and (not detected_sede or f.get("sede") == detected_sede)
            ]
            if len(candidate_facs) > 1:
                options_fac: List[ClarificationOption] = []
                clean_q = question.rstrip("?¿. \n")
                for f in candidate_facs[:4]:
                    code_val = str(f.get("id", ""))
                    opt_label = f"{f['facultad']} (Código: {code_val} | {f['sede']})"
                    opt_rephrased = f"{clean_q} en la {f['facultad']} (código {code_val})"
                    options_fac.append(
                        ClarificationOption(
                            label=opt_label,
                            code=code_val,
                            entity_id=code_val,
                            entity_type="facultad",
                            entity_name=f.get("facultad"),
                            level=None,
                            sede=f.get("sede"),
                            is_none_of_above=False,
                            rephrased_question=opt_rephrased,
                        )
                    )
                if len(options_fac) >= 2:
                    options_fac.append(
                        ClarificationOption(
                            label="Ninguna de las anteriores",
                            code=None,
                            entity_id=None,
                            entity_type="none",
                            entity_name=None,
                            level=None,
                            sede=None,
                            is_none_of_above=True,
                            rephrased_question=f"{clean_q} (búsqueda general por texto sin restricción de código de facultad)",
                        )
                    )
                    return ClarificationPayload(
                        message=(
                            f"Se identificaron múltiples facultades para '{' '.join(candidate_tokens)}' "
                            f"{'en ' + detected_sede if detected_sede else 'en distintas sedes'}. "
                            "Por favor seleccione la opción correspondiente o 'Ninguna de las anteriores':"
                        ),
                        entity_type="facultad",
                        original_question=question,
                        options=options_fac,
                    )
            return None

        programas = self._get_programas_catalog()
        scored_progs: List[Tuple[float, float, Dict[str, Any]]] = []

        ngrams = []
        n_tok = len(candidate_tokens)
        for n in range(1, min(4, n_tok + 1)):
            for i in range(n_tok - n + 1):
                ngrams.append(candidate_tokens[i : i + n])

        for p in programas:
            s1 = self._compute_fuzzy_score(candidate_tokens, p["_norm_name"])
            s3 = max((self._compute_fuzzy_score(ng, p["_norm_name"]) for ng in ngrams), default=0.0)
            base_score = max(s1, s3)
            if base_score >= 70.0:
                rank_boost = base_score
                if detected_sede and p.get("sede") == detected_sede:
                    rank_boost += 25.0
                elif detected_sede and p.get("sede") != detected_sede:
                    rank_boost -= 20.0
                if user_specified_level:
                    if mentions_pregrado and p.get("nivel") == "Pregrado":
                        rank_boost += 15.0
                    elif mentions_posgrado and p.get("nivel") != "Pregrado":
                        rank_boost += 15.0
                scored_progs.append((rank_boost, base_score, p))

        scored_progs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        candidate_pool = [
            p for _, s, p in scored_progs[:5]
            if s >= 75.0 and (not detected_sede or p.get("sede") == detected_sede)
        ]
        if not candidate_pool:
            candidate_pool = [p for _, s, p in scored_progs[:5] if s >= 75.0]

        if user_specified_level:
            if mentions_pregrado:
                candidate_pool = [p for p in candidate_pool if p.get("nivel") == "Pregrado"]
            elif mentions_posgrado:
                candidate_pool = [p for p in candidate_pool if p.get("nivel") != "Pregrado"]

        # Si hay más de 1 programa coincidente en la base de datos, disparar desambiguación interactiva;
        # si hay exactamente 1 programa único, retornar None.
        if len(candidate_pool) > 1:
            options: List[ClarificationOption] = []
            seen_keys = set()
            clean_q = question.rstrip("?¿. \n")
            clean_q_base = re.sub(
                r"(?:para el|en el)?\s*(?:programa|carrera)\s+.*$",
                "",
                clean_q,
                flags=re.IGNORECASE,
            ).strip()
            if not clean_q_base:
                clean_q_base = clean_q
            for p in candidate_pool:
                key = (p["programa"], p["nivel"], p["sede"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                code_val = str(p.get("id") or p.get("cod_programa") or "")
                opt_label = f"{p['programa']} (Código: {code_val} | {p['nivel']} - {p['sede']})"
                if detected_sede and detected_sede.lower().replace("sede ", "") in clean_q_base.lower():
                    opt_rephrased = f"{clean_q_base} para el programa {p['programa']} (código {code_val})"
                else:
                    opt_rephrased = f"{clean_q_base} para el programa {p['programa']} (código {code_val}) en {p['sede']}"
                options.append(
                    ClarificationOption(
                        label=opt_label,
                        code=code_val,
                        entity_id=code_val,
                        entity_type="programa",
                        entity_name=p.get("programa"),
                        level=p.get("nivel"),
                        sede=p.get("sede"),
                        is_none_of_above=False,
                        rephrased_question=opt_rephrased,
                    )
                )
                if len(options) >= 4:
                    break
            if len(options) >= 2:
                # SIEMPRE incluir la opción "Ninguna de las anteriores"
                none_rephrased = f"{clean_q} (búsqueda general por texto sin restricción de código de programa)"
                options.append(
                    ClarificationOption(
                        label="Ninguna de las anteriores",
                        code=None,
                        entity_id=None,
                        entity_type="none",
                        entity_name=None,
                        level=None,
                        sede=None,
                        is_none_of_above=True,
                        rephrased_question=none_rephrased,
                    )
                )
                return ClarificationPayload(
                    message=(
                        f"Se identificaron múltiples programas académicos para '{' '.join(candidate_tokens)}' "
                        f"{'en ' + detected_sede if detected_sede else 'en distintas sedes'} con diferentes niveles curriculares. "
                        "Por favor seleccione la opción correspondiente o 'Ninguna de las anteriores':"
                    ),
                    entity_type="programa",
                    original_question=question,
                    options=options,
                )
        return None

    def probe_entities(
        self,
        question: str,
        retrieved_tables: Optional[List[str]] = None,
        skip_clarification: bool = False,
    ) -> str:
        """
        Ejecuta el sondeo difuso sobre los catálogos presentes en `retrieved_tables`
        y retorna el bloque formateado con los IDs exactos para inyectar en el prompt del SLM.
        """
        prompt_block, _, _, _ = self.probe_entities_with_details(
            question, retrieved_tables, skip_clarification=skip_clarification
        )
        return prompt_block
