"""
Módulo de Sondeo Difuso de Catálogos (Active Value Grounding) - `src/rag/value_prober.py`.
Resuelve discrepancias léxicas entre el lenguaje natural informal del usuario
(abreviaturas como 'ing sistemas', ausencia de tildes o errores tipográficos como
'ingenieria sitemas') y los valores e identificadores oficiales almacenados en MariaDB.
"""

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from rapidfuzz import fuzz as rf_fuzz

    HAS_RAPIDFUZZ = True
except ImportError:
    rf_fuzz = None
    HAS_RAPIDFUZZ = False

from src.engine.db_executor import MariaDBReadOnlyExecutor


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
        "admitidos",
        "admitido",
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

    @classmethod
    def extract_candidate_info(cls, question: str) -> Tuple[List[str], Optional[str], bool]:
        """
        Extrae de la pregunta del usuario:
        - `candidate_tokens`: tokens candidatos de dominio (descartando stopwords, números y sedes).
        - `detected_sede`: nombre oficial de la sede si fue mencionada en la pregunta.
        - `mentions_posgrado`: True si el usuario solicita explícitamente un nivel de posgrado.
        """
        norm_q = cls._normalize_text(question)
        tokens = norm_q.split()

        detected_sede: Optional[str] = None
        for tok in tokens:
            if tok in cls.SEDE_TOKENS:
                detected_sede = cls.SEDE_TOKENS[tok]
                break

        mentions_posgrado = any(tok in cls.POSGRADO_KEYWORDS for tok in tokens)

        candidate_tokens: List[str] = []
        for tok in tokens:
            if len(tok) <= 2 or tok.isdigit():
                continue
            if tok in cls.STOPWORDS_ES or tok in cls.SEDE_TOKENS:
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
            if hasattr(rf_fuzz, "partial_token_set_ratio"):
                partial_score = float(rf_fuzz.partial_token_set_ratio(query_phrase, target_norm))
            elif hasattr(rf_fuzz, "partial_ratio"):
                partial_score = float(rf_fuzz.partial_ratio(query_phrase, target_norm))
            else:
                partial_score = tset_score
            hybrid_ratio = max(tset_score, (0.4 * tset_score) + (0.6 * partial_score))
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

    def _get_programas_catalog(self) -> List[Dict[str, Any]]:
        """Carga y almacena en caché el catálogo completo de `programa` unido con `nivel`, `facultad` y `sede`."""
        if "programa" not in self._catalog_cache:
            sql = """
                SELECT
                    p.id,
                    p.cod_programa,
                    p.programa,
                    p.activo,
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

    def probe_entities(self, question: str, retrieved_tables: List[str]) -> str:
        """
        Ejecuta el sondeo difuso sobre los catálogos presentes en `retrieved_tables`
        y retorna el bloque formateado con los IDs exactos para inyectar en el prompt del SLM.
        """
        candidate_tokens, detected_sede, mentions_posgrado = self.extract_candidate_info(question)
        if not candidate_tokens:
            return ""

        tables_set = set(retrieved_tables)
        sections: List[str] = []

        # 1. Sondeo en `programa` (umbral >= 70.0, Top-5)
        if "programa" in tables_set:
            programas = self._get_programas_catalog()
            scored_progs: List[Tuple[float, float, Dict[str, Any]]] = []
            for p in programas:
                base_score = self._compute_fuzzy_score(candidate_tokens, p["_norm_name"])
                if base_score >= 70.0:
                    # Ordenamiento secundario: priorizar coincidencia de sede y Pregrado por defecto
                    rank_boost = base_score
                    if detected_sede and p.get("sede") == detected_sede:
                        rank_boost += 15.0
                    elif detected_sede and p.get("sede") != detected_sede:
                        rank_boost -= 10.0
                    if not mentions_posgrado and p.get("nivel") == "Pregrado":
                        rank_boost += 8.0
                    scored_progs.append((rank_boost, base_score, p))

            scored_progs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_progs = scored_progs[:5]
            if top_progs:
                lines = ["-- Catálogo `programa` (coincidencias cercanas):"]
                for _, sim_score, p in top_progs:
                    lines.append(
                        f"--   id='{p['id']}', programa='{p['programa']}', "
                        f"nivel='{p['nivel']}', tipo_nivel='{p['tipo_nivel']}', "
                        f"facultad='{p['facultad']}', sede='{p['sede']}' (similitud: {sim_score:.0f}%)"
                    )
                sections.append("\n".join(lines))

        # 2. Sondeo en `facultad` (umbral >= 72.0, Top-5)
        if "facultad" in tables_set:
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
            top_facs = scored_facs[:5]
            if top_facs:
                lines = ["-- Catálogo `facultad` (coincidencias cercanas):"]
                for _, sim_score, f in top_facs:
                    lines.append(
                        f"--   id={f['id']}, facultad='{f['facultad']}', "
                        f"sede='{f['sede']}' (similitud: {sim_score:.0f}%)"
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
                lines = ["-- Catálogo `uab` (coincidencias cercanas):"]
                for _, sim_score, u in top_uabs:
                    lines.append(
                        f"--   id='{u['id']}', cod_uab='{u['cod_uab']}', uab='{u['uab']}', "
                        f"facultad='{u['facultad']}', sede='{u['sede']}' (similitud: {sim_score:.0f}%)"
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
                        lines = ["-- Catálogo `asignatura` (coincidencias cercanas):"]
                        for sim_score, a in top_asigs:
                            lines.append(
                                f"--   id='{a['id']}', nombre='{a['nombre']}', "
                                f"creditos={a['creditos']}, cod_uab='{a['cod_uab']}' (similitud: {sim_score:.0f}%)"
                            )
                        sections.append("\n".join(lines))
                except Exception:
                    pass

        if not sections:
            return ""

        header = "-- VALORES REALES ENCONTRADOS EN LA BASE DE DATOS (FILTRAR POR ESTOS IDs EXACTOS):"
        return header + "\n" + "\n".join(sections)
