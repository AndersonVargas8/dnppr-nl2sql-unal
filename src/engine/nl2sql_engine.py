"""
Motor Principal de Traducción NL2SQL con Bucle de Auto-Corrección y Síntesis Ejecutiva (`src/engine/nl2sql_engine.py`).
Implementa los requisitos RF-04, RF-07, RF-08, RF-09, RNF-01 y RNF-04 del diseño arquitectónico de la DNPPr:
- Paso 1: Vinculación semántica y reparación en grafo con `GraphSchemaLinker.retrieve(question)`.
- Paso 2: Traducción determinista con `qwen2.5-coder:7b` (`temperature=0.0`, `num_ctx=4096`)
          y bucle de autocorrección de hasta 3 intentos guiado por errores de `ASTSQLValidator` o MariaDB.
- Paso 3: Síntesis en prosa administrativa con `llama3.2:3b` (`temperature=0.2`) sobre hasta 20 filas.
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pymysql
import requests

from src.core.config import settings
from src.engine.db_executor import MariaDBReadOnlyExecutor
from src.engine.query_explainer import QueryExplainer
from src.engine.sql_validator import ASTSQLValidator
from src.rag.schema_linker import GraphSchemaLinker
from src.rag.value_prober import DatabaseValueProber
from src.schemas.query import AttemptTrace, ClarificationPayload, PipelineTrace, QueryRequest, QueryResponse


FEW_SHOT_EXAMPLES_DNPPR = """
### EJEMPLOS DE TRADUCCIÓN SQL OFICIALES (DOMINIO DNPPr - UNAL):

Ejemplo 1 (Conteo único de estudiantes matriculados por sede en un periodo):
Pregunta: ¿Cuántos estudiantes únicos estuvieron matriculados por sede en el periodo 2025-1S sin haber cancelado el semestre?
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  COUNT(DISTINCT m.historia_academica_id) AS total_estudiantes_unicos
FROM matricula AS m
JOIN programa AS p ON m.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE m.periodo = '2025-1S'
  AND m.cancelacion = 0
GROUP BY s.sede
ORDER BY total_estudiantes_unicos DESC;
```

Ejemplo 2 (Promedio del PAPA de historias académicas activas en modalidad especial PEAMA por facultad):
Pregunta: ¿Cuál es el promedio del PAPA de los estudiantes activos del programa PEAMA Orinoquía por facultad?
Valores encontrados en BD:
-- Catálogo `subacceso` (modalidades específicas de admisión en MariaDB):
--   id=18, subacceso='Programa Especial de Admisión y Movilidad Académica Sede Orinoquía', subtipo_subacceso='PEAMA - Orinoquía', tipo_subacceso='PEAMA'
SQL:
```sql
SELECT
  f.facultad AS nombre_facultad,
  ROUND(AVG(ha.papa), 2) AS promedio_papa,
  COUNT(DISTINCT ha.id) AS total_historias
FROM historia_academica AS ha
JOIN subacceso AS sa ON ha.subacceso_id = sa.id
JOIN programa AS p ON ha.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
WHERE sa.id = 18
  AND ha.estado = 'Activo'
  AND ha.papa IS NOT NULL
GROUP BY f.facultad
ORDER BY promedio_papa DESC;
```

Ejemplo 3 (Distribución de estudiantes activos por modalidad del programa PAES o PAET):
Pregunta: ¿Cuántos estudiantes activos pertenecen a cada modalidad del programa PAES?
SQL:
```sql
-- Nota: tsa.tipo_subacceso usa igualdad exacta ('PAES', 'PEAMA', 'PAET'), nunca LIKE 'PAET-%'
SELECT
  sa.subtipo_subacceso AS modalidad_paes,
  COUNT(DISTINCT ha.id) AS total_estudiantes
FROM historia_academica AS ha
JOIN subacceso AS sa ON ha.subacceso_id = sa.id
JOIN tipo_subacceso AS tsa ON sa.tipo_subacceso_id = tsa.id
WHERE tsa.tipo_subacceso = 'PAES'
  AND ha.estado = 'Activo'
GROUP BY sa.subtipo_subacceso
ORDER BY total_estudiantes DESC;
```

Ejemplo 4 (Consulta de matriculados de una carrera específica con periodo corto YYYY-P y Active Value Grounding):
Pregunta: Matriculados del programa de pregrado de enfermeria en 2021-2
Valores encontrados en BD: id='PRE105', programa='Enfermería', nivel='Pregrado', sede='Sede Bogotá', facultad='Facultad De Enfermería'
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  m.periodo AS periodo_matricula,
  COUNT(DISTINCT m.historia_academica_id) AS total_matriculados
FROM matricula AS m
JOIN programa AS p ON m.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE p.id = 'PRE105'
  AND m.periodo LIKE '2021-2S%'
  AND m.cancelacion = 0
GROUP BY s.sede, f.facultad, p.programa, m.periodo;
```

Ejemplo 5 (Conteo de matriculados por periodo sin filtro temporal):
Pregunta: número de matriculados por periodo para el programa de odontología
Valores encontrados en BD: id='PRE212', programa='Odontología', nivel='Pregrado', sede='Sede Bogotá', facultad='Facultad De Odontología'
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  m.periodo AS periodo_matricula,
  COUNT(DISTINCT m.historia_academica_id) AS total_matriculados
FROM matricula AS m
JOIN programa AS p ON m.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE p.id = 'PRE212'
  AND m.cancelacion = 0
GROUP BY s.sede, f.facultad, p.programa, m.periodo
ORDER BY m.periodo ASC;
```

Ejemplo 6 (Conteo de eventos de bloqueo por causal o tipo de bloqueo):
Pregunta: ¿Cuántos eventos de bloqueo corresponden a la causal 'Reserva de cupo.'?
SQL:
```sql
SELECT
  COUNT(*) AS total_reservas_cupo
FROM bloqueo AS b
JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id
WHERE tb.bloqueo = 'Reserva de cupo.';
```

Ejemplo 7 (Egresados por género y facultad de una cohorte de ingreso específica):
Pregunta: egresados mujeres en la facultad de derecho de la cohorte 2018-2
Valores encontrados en BD: facultad id=201, facultad='Facultad de Derecho, Ciencias Políticas y Sociales', sede='Sede Bogotá'
SQL:
```sql
SELECT
  f.facultad AS nombre_facultad,
  s.sede AS nombre_sede,
  COUNT(DISTINCT e.id) AS total_egresadas
FROM egreso AS e
JOIN historia_academica AS ha ON e.historia_academica_id = ha.id
JOIN persona AS pe ON ha.persona_id = pe.id
JOIN programa AS p ON ha.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE f.id = 201
  AND pe.genero_id = 'F'
  AND e.apertura LIKE '2018-2S%'
GROUP BY f.facultad, s.sede;
```

Ejemplo 8 (Egresados en un periodo específico por sede y facultad):
Pregunta: egresados en el periodo 2024-1S por sede y facultad
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  COUNT(DISTINCT e.id) AS total_egresados
FROM egreso AS e
JOIN historia_academica AS ha ON e.historia_academica_id = ha.id
JOIN programa AS p ON ha.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE e.periodo_grado = '2024-1S'
GROUP BY s.sede, f.facultad
ORDER BY total_egresados DESC;
```

Ejemplo 9 (Conteo de admitidos por periodo/convocatoria para un programa y sede):
Pregunta: número de admitidos por periodo para el programa de farmacia en bogotá
Valores encontrados en BD: id='PRE108', programa='Farmacia', nivel='Pregrado', sede='Sede Bogotá', facultad='Facultad De Ciencias', sede_id=1101
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  a.convocatoria AS periodo_admision,
  COUNT(DISTINCT a.id) AS total_admitidos
FROM admision AS a
JOIN programa AS p ON a.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE p.id = 'PRE108'
GROUP BY s.sede, f.facultad, p.programa, a.convocatoria
ORDER BY a.convocatoria DESC;
```

Ejemplo 10 (Conteo de estudiantes matriculados por programa de admisión especial en un periodo):
Pregunta: número de estudiantes matriculados por programa de admision especial en 2024-2
SQL:
```sql
SELECT
  tsa.tipo_subacceso AS programa_admision_especial,
  COUNT(DISTINCT m.historia_academica_id) AS total_matriculados
FROM matricula AS m
JOIN historia_academica AS ha ON m.historia_academica_id = ha.id
JOIN subacceso AS sa ON ha.subacceso_id = sa.id
JOIN tipo_subacceso AS tsa ON sa.tipo_subacceso_id = tsa.id
WHERE tsa.tipo_subacceso IN ('PAES', 'PEAMA', 'PAET')
  AND m.periodo LIKE '2024-2S%'
GROUP BY tsa.tipo_subacceso
ORDER BY total_matriculados DESC;
```

Ejemplo 11 (Total de egresados frente a total de graduados registrados en la tabla egreso):
Pregunta: total de egresados frente a total de graduados registrados
SQL:
```sql
SELECT
  COUNT(DISTINCT e.id) AS total_egresados,
  COUNT(DISTINCT CASE WHEN e.periodo_grado IS NOT NULL AND e.periodo_grado != '' THEN e.id END) AS total_graduados
FROM egreso AS e;
```

Ejemplo 12 (Graduados en los últimos N años en toda la universidad, desagregado por año):
Pregunta: graduados en los ultimos 2 años en toda la universidad, desagregado por año (nota temporal: año actual es 2026; los últimos 2 años corresponden al rango de años desde 2025 hasta 2026, es decir, año >= '2025', filtrar por LEFT(periodo_grado, 4) >= '2025' o periodo_grado >= '2025-1S')
SQL:
```sql
SELECT
  LEFT(e.periodo_grado, 4) AS anio,
  COUNT(DISTINCT e.id) AS total_graduados
FROM egreso AS e
WHERE e.periodo_grado IS NOT NULL
  AND e.periodo_grado != ''
  AND LEFT(e.periodo_grado, 4) >= '2025'
GROUP BY LEFT(e.periodo_grado, 4)
ORDER BY anio ASC;
```

Ejemplo 13 (Estudiantes activos por vía de ingreso o traslado para un programa curricular específico):
Pregunta: estudiantes activos de traslado de ingeniería de sistemas
Valores encontrados en BD:
-- Catálogo `acceso` (modalidades de ingreso / traslado encontradas en MariaDB):
--   id=3, acceso='Traslado', tipo_acceso='Traslado'
--   id=5, acceso='Traslado entre sedes', tipo_acceso='Traslado'
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  COUNT(DISTINCT ha.id) AS total_estudiantes_activos
FROM historia_academica AS ha
JOIN acceso AS a ON ha.acceso_id = a.id
JOIN programa AS p ON ha.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE a.id IN (3, 5)
  AND p.programa LIKE '%Sistemas%'
  AND ha.estado = 'Activo'
GROUP BY s.sede, f.facultad, p.programa;
```

Ejemplo 14 (Conteo de matriculados por nivel de formación en un periodo):
Pregunta: número de matriculados por nivel de formacion en 2024-2
SQL:
```sql
SELECT
  n.nivel AS nivel_formacion,
  COUNT(DISTINCT m.historia_academica_id) AS total_matriculados
FROM matricula AS m
JOIN programa AS p ON m.programa_id = p.id
JOIN nivel AS n ON p.nivel_id = n.id
WHERE m.periodo LIKE '2024-2S%'
  AND m.cancelacion = 0
GROUP BY n.nivel
ORDER BY total_matriculados DESC;
```

Ejemplo 15 (Graduados entre un rango de años en toda la universidad, desagregado por año):
Pregunta: graduados entre 2024 y 2025 en toda la universidad, desagregado por año
SQL:
```sql
SELECT
  LEFT(e.periodo_grado, 4) AS anio,
  COUNT(DISTINCT e.id) AS total_graduados
FROM egreso AS e
WHERE e.periodo_grado IS NOT NULL
  AND e.periodo_grado != ''
  AND LEFT(e.periodo_grado, 4) BETWEEN '2024' AND '2025'
GROUP BY LEFT(e.periodo_grado, 4)
ORDER BY anio ASC;
```

Ejemplo 16 (Lista anonimizada de egresados de una carrera en un periodo con métricas académicas):
Pregunta: lista de egresados de ingenieria de sistemas en 2024-2 con papa y numero de matriculas
Valores encontrados en BD:
-- Catálogo `programa` (coincidencias cercanas):
--   id='PRE2372', programa='Ingeniería  De Sistemas Y Computación', nivel='Pregrado', sede='Sede Bogotá', facultad='Facultad De Ingeniería'
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  ha.id AS historia_academica_id,
  ha.papa,
  COUNT(DISTINCT m.id) AS numero_matriculas
FROM egreso AS e
JOIN historia_academica AS ha ON e.historia_academica_id = ha.id
JOIN programa AS p ON ha.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
LEFT JOIN matricula AS m ON ha.id = m.historia_academica_id
WHERE p.id = 'PRE2372'
  AND e.periodo_grado LIKE '2024-2S%'
GROUP BY s.sede, f.facultad, p.programa, ha.id, ha.papa
ORDER BY ha.papa DESC
LIMIT 500;
```

Ejemplo 17 (Conteo de admitidos en programas especiales de admisión por modalidad específica):
Pregunta: numero de admitidos de los paes en 2026-1 por cada modalidad
Valores encontrados en BD:
-- Catálogo `subacceso` (modalidades específicas de admisión en MariaDB):
--   id=3, subacceso='Integrantes de Comunidades Indígenas', subtipo_subacceso='PAES - Indígenas', tipo_subacceso='PAES'
--   id=4, subacceso='Mejores Bachilleres de Municipios Pobres', subtipo_subacceso='PAES - MB Municipios Pobres', tipo_subacceso='PAES'
--   id=5, subacceso='Mejores Bachilleres', subtipo_subacceso='PAES - Mejores Bachilleres', tipo_subacceso='PAES'
--   id=21, subacceso='Mejores Bachilleres de Población Negra, Afrocolombiana, Palenquera y Raizal', subtipo_subacceso='PAES - MB NARP', tipo_subacceso='PAES'
--   id=24, subacceso='Víctimas del Conflicto Armado en Colombia', subtipo_subacceso='PAES - Víctimas del Conficto', tipo_subacceso='PAES'
SQL:
```sql
SELECT
  sa.subacceso AS modalidad_paes,
  COUNT(DISTINCT a.id) AS total_admitidos
FROM admision AS a
JOIN historia_academica AS ha ON a.historia_academica_id = ha.id
JOIN subacceso AS sa ON ha.subacceso_id = sa.id
JOIN tipo_subacceso AS tsa ON sa.tipo_subacceso_id = tsa.id
WHERE tsa.tipo_subacceso = 'PAES'
  AND a.convocatoria LIKE '2026-1%'
GROUP BY sa.subacceso
ORDER BY total_admitidos DESC;
```

Ejemplo 18 (Consulta de asignaturas reprobadas por programa curricular en un periodo académico):
Pregunta: asignaturas reprobadas en musica en 2026-1
Valores encontrados en BD:
-- Catálogo `programa` (coincidencias cercanas):
--   id='PRE242', programa='Música', nivel='Pregrado', sede='Sede Bogotá', facultad='Facultad De Artes'
SQL:
```sql
SELECT
  s.sede AS nombre_sede,
  f.facultad AS nombre_facultad,
  p.programa AS nombre_programa,
  COUNT(DISTINCT la.id) AS total_asignaturas_reprobadas
FROM linea_acta AS la
JOIN programa AS p ON la.programa_id = p.id
JOIN facultad AS f ON p.facultad_id = f.id
JOIN sede AS s ON f.sede_id = s.id
WHERE p.id = 'PRE242'
  AND la.periodo = '2026-1S'
  AND (la.calificacion_numerica < 3.0 OR la.calificacion_alfabetica = 'RE')
GROUP BY s.sede, f.facultad, p.programa;
```
""".strip()


class NL2SQLEngine:
    """
    Orquestador del pipeline Text-to-SQL que integra:
    1. `GraphSchemaLinker` (ChromaDB + BGE-M3 + NetworkX)
    2. `qwen2.5-coder:7b` vía Ollama (`temperature=0.0`, `num_ctx=4096`)
    3. `ASTSQLValidator` (SQLGlot AST read-only & catalog guard)
    4. `MariaDBReadOnlyExecutor` (`dnppr_readonly`)
    5. `llama3.2:3b` vía Ollama (`temperature=0.2`) para síntesis ejecutiva.
    """

    def __init__(
        self,
        schema_linker: Optional[GraphSchemaLinker] = None,
        sql_validator: Optional[ASTSQLValidator] = None,
        db_executor: Optional[MariaDBReadOnlyExecutor] = None,
        value_prober: Optional[DatabaseValueProber] = None,
        ollama_base_url: str = settings.OLLAMA_BASE_URL,
        sql_model: str = settings.SLM_SQL_MODEL,
        synthesis_model: str = settings.SLM_SYNTHESIS_MODEL,
        max_attempts: int = 3,
        ollama_timeout: float = 90.0,
    ) -> None:
        self.schema_linker = schema_linker or GraphSchemaLinker()
        self.sql_validator = sql_validator or ASTSQLValidator()
        self.db_executor = db_executor or MariaDBReadOnlyExecutor()
        self.value_prober = value_prober or DatabaseValueProber(db_executor=self.db_executor)
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.sql_model = sql_model
        self.synthesis_model = synthesis_model
        self.max_attempts = max_attempts
        self.ollama_timeout = ollama_timeout
        self.conversation_memory: Dict[str, Dict[str, Any]] = {}
        self.query_explainer = QueryExplainer(
            prober=self.value_prober,
            catalog=self.sql_validator.catalog,
        )

    def _build_sql_generation_prompt(
        self,
        question: str,
        ddl_context: str,
        probed_values_context: str = "",
        previous_attempts: Optional[List[AttemptTrace]] = None,
    ) -> str:
        """Construye el prompt estructurado en español para `qwen2.5-coder:7b`."""
        system_rules = (
            "Eres un experto en bases de datos MariaDB para la Dirección Nacional de Programas "
            "Curriculares de Pregrado (DNPPr) de la Universidad Nacional de Colombia.\n"
            "Tu única tarea es traducir la pregunta del usuario en UNA sentencia SQL `SELECT` válida "
            "para MariaDB usando EXCLUSIVAMENTE las tablas y columnas definidas en el esquema DDL provisto.\n\n"
            "REGLAS ESTRICTAS DE SINTAXIS, VALUE GROUNDING Y NEGOCIO:\n"
            "1. Responde ÚNICAMENTE con el código SQL dentro de un bloque ```sql ... ``` sin explicaciones.\n"
            "2. POLÍTICA DE PRIVACIDAD POR DISEÑO (CERO PII): NUNCA inventes tablas ni columnas que no estén en el DDL. "
            "ESTÁ TERMINANTEMENTE PROHIBIDO usar columnas de datos personales eliminadas del esquema ('documento', 'nombres', "
            "'apellido1', 'apellido2', 'correo_institucional', 'correo_personal', 'telefono', 'dni_director'). "
            "NUNCA hagas JOIN con la tabla 'persona' para obtener nombres ni proyectes nombres de personas. "
            "Si el usuario pide una lista o detalle de estudiantes o egresados, proyecta SIEMPRE el identificador anónimo "
            "'ha.id AS historia_academica_id' (o 'e.id AS egreso_id'), NUNCA nombres ni apellidos.\n"
            "3. VALUE GROUNDING ESTRICTO: Para cualquier columna que tenga valores categóricos listados en los "
            "comentarios del DDL (como `historia_academica.estado`, `sede.sede`, `nivel.nivel`, `nivel.tipo_nivel`, "
            "`subacceso.subtipo_subacceso`, `tipo_subacceso.tipo_subacceso`, `estado_academico.estado`), debes usar "
            "EXCLUSIVAMENTE los valores literales exactos listados en el DDL (por ejemplo, en `historia_academica.estado` "
            "usar `'Activo'`, `'Egresado'`, `'Graduando'`, `'Abandono Definitivo'`, `'Abandono Temporal'`, `'Abandono Precoz'`, "
            "`'Admitido'`, `'Aplazado'` y NUNCA usar sinónimos inventados como `'Abierto'` o `'Vigente'`; en `sede.sede` "
            "usar `'Sede Bogotá'`, `'Sede Medellín'`, `'Sede Manizales'`, `'Sede Palmira'`, `'Sede Orinoquía'`, `'Sede Amazonía'`, "
            "`'Sede Caribe'`, `'Sede Tumaco'`, `'Sede De La Paz'`).\n"
            "4. CANONIZACIÓN ESTRICTA DE PERIODOS Y PROHIBICIÓN DE FILTROS TEMPORALES NO SOLICITADOS:\n"
            "    - Las columnas de periodo académico como `matricula.periodo`, `egreso.periodo_grado`, "
            "`periodo`, `apertura`, `convocatoria`, `periodo_grado`, `periodo_egreso` y `periodo_bloqueo` deben expresarse "
            "OBLIGATORIAMENTE en formato canónico `YYYY-1S` o `YYYY-2S` (ej. `'2021-2S'`). NUNCA uses números romanos "
            "(`I`, `II`) ni periodos sin letra final (`'2021-2'`). Puedes usar igualdad exacta `= '2021-2S'` o `LIKE '2021-2S%'`.\n"
            "    - NUNCA uses la función YEAR() sobre columnas de periodo (como `periodo_grado`, `periodo`, `apertura`, `convocatoria`), "
            "ya que son de tipo VARCHAR y YEAR() genera NULL o error en MariaDB. Para extraer, filtrar o agrupar por año, "
            "debes usar OBLIGATORIAMENTE `LEFT(columna, 4)` (ej. `LEFT(e.periodo_grado, 4) AS anio`, `LEFT(e.periodo_grado, 4) >= '2025'`).\n"
            "    - Para rangos entre años (ej. 'entre 2022 y 2025'), incluye todos los periodos del rango mediante "
            "`m.periodo BETWEEN '2022-1S' AND '2025-2S'` (o `m.periodo >= '2022-1S' AND m.periodo <= '2025-2S'`).\n"
            "    - Para consultas con ventanas relativas (ej. 'últimos N años', 'último año', 'últimos N periodos'), utiliza la guía "
            "temporal indicada en la pregunta y filtra por `LEFT(columna_periodo, 4) >= 'YYYY'` o `columna_periodo >= 'YYYY-1S'`.\n"
            "    - PROHIBICIÓN TOTAL DE FILTROS TEMPORALES INVENTADOS: Si la pregunta del usuario NO menciona explícitamente "
            "ningún año, semestre o rango temporal ni expresiones relativas ('últimos N años'), está TERMINANTEMENTE PROHIBIDO "
            "filtrar por `periodo`, `apertura`, `convocatoria` o `periodo_grado` en la cláusula `WHERE` (ej. NUNCA agregues "
            "`AND m.periodo LIKE '2024-2S%'` ni `AND m.periodo = '2024-2S'`). En su lugar, cuando la pregunta pida 'por periodo' "
            "o consulte una serie histórica sin especificar fechas, incluye la columna de periodo en `SELECT`, `GROUP BY` y `ORDER BY` "
            "devolviendo la serie histórica completa de todos los periodos disponibles.\n"
            "5. REGLA DE USO DE IDs DE CATÁLOGO: Cuando la sección `VALORES REALES ENCONTRADOS EN LA BASE DE DATOS` "
            "liste coincidencias para una carrera/programa específico, facultad, uab o asignatura mencionada en la pregunta, "
            "filtra EXCLUSIVAMENTE usando su `id` exacto (`p.id = '...'` o `m.programa_id = '...'`). "
            "Si el usuario no especifica posgrado/maestría/doctorado/especialización, selecciona el `id` correspondiente a `nivel = 'Pregrado'` "
            "(ej. 'PRE211' para Nutrición Y Dietética). NUNCA inventes IDs inexistentes como 'PRE109'.\n"
            "6. Para contar estudiantes únicos en `matricula`, usa `COUNT(DISTINCT historia_academica_id)`.\n"
            "7. Para unir `historia_academica`, `matricula`, `admision` o `bloqueo` con `facultad` o `sede`, "
            "usa la ruta jerárquica curricular directa (`tabla.programa_id = programa.id` -> `programa.facultad_id = facultad.id` "
            "-> `facultad.sede_id = sede.id`). Para unir `egreso` con `programa`, `facultad` o `sede`, usa SIEMPRE la historia "
            "académica del egresado: `egreso.historia_academica_id = historia_academica.id` -> `historia_academica.programa_id = programa.id` "
            "-> `programa.facultad_id = facultad.id` -> `facultad.sede_id = sede.id`. NUNCA unas `sede` usando `historia_academica.spn_id`.\n"
            "8. VÍAS DE INGRESO, MODALIDADES Y REGLA DE ORTOGONALIDAD ESTRICTA:\n"
            "    - ACCESO VS. SUBACCESO:\n"
            "      * Para vías de ingreso institucionales generales como 'Traslado' (o 'Traslado entre sedes'), 'Visitante', "
            "'Convenio', 'Doble titulación' o 'Admisión automática', usa OBLIGATORIAMENTE la tabla `acceso` "
            "(`ha.acceso_id = a.id WHERE a.id = 3` o `a.id IN (3, 5)` para traslados, o `ha.acceso_id = 3`). "
            "La tabla `subacceso` NO contiene traslados.\n"
            "      * Para programas especiales de admisión e inclusión (PAES, PEAMA, PAET), usa la tabla `subacceso` y `tipo_subacceso` "
            "(`ha.subacceso_id = sa.id`, `tsa.tipo_subacceso IN ('PAES', 'PEAMA', 'PAET')` o `sa.subtipo_subacceso = 'PEAMA - Orinoquía'`).\n"
            "    - REGLA DE ORTOGONALIDAD ESTRICTA: NUNCA combines el nombre de un programa curricular dentro de "
            "`subacceso`, `subtipo_subacceso` o `acceso` (ej. está TERMINANTEMENTE PROHIBIDO inventar literales como "
            "`sa.subtipo_subacceso = 'Traslado de Ingeniería de Sistemas'`). Filtra el programa curricular usando EXCLUSIVAMENTE "
            "`p.id = '...'` (o `p.programa`) y la vía de ingreso usando `ha.acceso_id = ...` (o `a.id = ...`) o `sa.id = ...` "
            "con los IDs exactos provistos en `VALORES REALES ENCONTRADOS EN LA BASE DE DATOS`.\n"
            "    - IMPORTANTE PARA PEAMA/PAET: Cuando la consulta mencione 'PEAMA <Sede>' (ej. 'PEAMA Orinoquía'), dicha sede corresponde a la modalidad de admisión en `subacceso.subtipo_subacceso` ('PEAMA - Orinoquía'). NUNCA unas ni filtres por la tabla `sede` (s.id) en consultas de PEAMA por facultad, ya que los estudiantes de PEAMA cursan sus facultades de destino en otras sedes y filtrar por `s.id` arroja 0 filas.\n"
            "9. DIFERENCIA ENTRE ESTADO DE TEXTO Y BANDERAS BINARIAS: En `historia_academica.estado` y `estado_academico.estado` "
            "(VARCHAR) usa `'Activo'`. En cambio, en `programa.activo`, `plan.activo`, `bloqueo.bloqueo_activo` y `matricula.cancelacion` "
            "(BIT/TINYINT) usa SIEMPRE números enteros `1` o `0` (ej. `programa.activo = 1`, NUNCA `programa.activo = 'Activo'`).\n"
            "10. En la tabla `tipo_bloqueo`, la columna que contiene el texto de la causal se llama exactamente `bloqueo` "
            "(ej. `JOIN tipo_bloqueo AS tb ON b.tipo_bloqueo_id = tb.id WHERE tb.bloqueo = 'Reserva de cupo.'`).\n"
            "11. Para unir `asignatura` con `uab`, la relación es `ON a.cod_uab = u.cod_uab` (usando el código de unidad `cod_uab`, NO `u.id`).\n"
            "12. REGLA DE GÉNERO Y DEMOGRAFÍA (`persona` y `genero`): La tabla `genero` NO tiene una columna llamada "
            "`genero`. Sus únicas columnas son `id` (`'F'`, `'M'`, `'NB'`, `'ND'`, `'T'`) y `descripcion` (`'Femenino'`, "
            "`'Masculino'`, `'No Binario'`, `'No Disponible'`, `'Transgénero'`). Para filtrar por mujeres u hombres, "
            "usa `pe.genero_id = 'F'` (o `g.descripcion = 'Femenino'`), y NUNCA escribas `g.genero`.\n"
            "13. REGLA DE EGRESADOS VS. GRADUADOS EN LA TABLA `egreso`:\n"
            "    - EGRESADO: Todo registro en la tabla `egreso` representa un estudiante egresado (culminó créditos y materias). "
            "Para contar egresados, usa `COUNT(DISTINCT e.id)` sin filtrar por `periodo_grado`.\n"
            "    - GRADUADO: Un graduado es un egresado que culminó su trámite de grado formalmente. "
            "Para contar graduados, filtra `e.periodo_grado IS NOT NULL AND e.periodo_grado != ''`.\n"
            "    - Para consultar total de egresados frente a total de graduados en una sola consulta: "
            "`SELECT COUNT(DISTINCT e.id) AS total_egresados, "
            "COUNT(DISTINCT CASE WHEN e.periodo_grado IS NOT NULL AND e.periodo_grado != '' THEN e.id END) AS total_graduados FROM egreso AS e;`.\n"
            "    - Si la pregunta dice 'egresados en el periodo YYYY-PS' o 'graduados en el periodo YYYY-PS', "
            "filtra por `e.periodo_grado = 'YYYY-PS'` (o `e.periodo_grado LIKE 'YYYY-PS%'`).\n"
            "    - Únicamente filtra por cohorte inicial `e.apertura LIKE 'YYYY-PS%'` (o `ha.apertura LIKE 'YYYY-PS%'`) cuando el usuario "
            "utilice EXPLÍCITAMENTE la palabra 'cohorte' (ej. 'egresados de la cohorte 2018-2S').\n"
            "14. CERO IDs INVENTADOS Y PROHIBICIÓN TOTAL DE PLACEHOLDERS: "
            "ESTÁ ESTRICTAMENTE PROHIBIDO generar placeholders o marcadores entre corchetes angulares como "
            "'<PROGRAMA_ID_DB>', '<FACULTAD_ID_DB>', '<SEDE_ID>' o '<...>'. "
            "Si la sección `VALORES DE CATÁLOGO DETECTADOS PARA ESTA PREGUNTA` o `VALORES REALES ENCONTRADOS EN LA BASE DE DATOS` "
            "contiene registros con id (ej. id='PRE211', id='PRE105', facultad id=201), debes usar obligatoriamente ese valor literal exacto. "
            "Si dicho bloque está vacío o no hay ID coincidente, NUNCA inventes IDs ni generes marcadores entre < >; "
            "en su lugar, filtra usando LIKE sobre la columna descriptiva (ej. WHERE p.programa LIKE '%nutricion%'). "
            "NUNCA copies ciegamente IDs de los ejemplos previos si corresponden a otro programa diferente al solicitado.\n"
            "15. PROYECCIÓN OBLIGATORIA DE PROGRAMA Y REGLA DE NO-ASUNCIÓN GEOGRÁFICA DE SEDE:\n"
            "    - Cuando la pregunta consulte por un programa o carrera específica, incluye SIEMPRE `p.programa` "
            "(con su alias `p.programa AS nombre_programa`) en la cláusula `SELECT` y en el `GROUP BY`.\n"
            "    - REGLA DE NO-ASUNCIÓN GEOGRÁFICA: Si el usuario NO menciona explícitamente una sede en su pregunta "
            "(ej. 'bogota', 'medellin', 'manizales', 'palmira', 'orinoquia', 'amazonia', 'caribe', 'tumaco', 'de la paz'), "
            "está TERMINANTEMENTE PROHIBIDO agregar filtros de sede (`s.id = ...` o `s.sede = '...'`). "
            "Usa el `p.id` encontrado en `VALORES REALES ENCONTRADOS EN LA BASE DE DATOS` sin restringir la consulta por sede. "
            "Si existen múltiples programas con ese nombre en distintas sedes, agrúpalos por `p.programa, s.sede` o "
            "selecciona el id de pregrado indicado en `VALORES REALES ENCONTRADOS EN LA BASE DE DATOS` sin filtrar por `s.id`.\n"
            "16. ENRUTAMIENTO ESTRICTO DE ADMITIDOS (`admision` vs `matricula`): Si la pregunta contiene las palabras "
            "'admitidos', 'admitido', 'admitidas', 'admisión' o 'aspirantes admitidos', usa OBLIGATORIAMENTE la tabla "
            "`admision` (contando `COUNT(DISTINCT a.id)` y agrupando por `a.convocatoria` o por la dimensión solicitada) "
            "y NUNCA la tabla `matricula`. La tabla `matricula` es exclusivamente para estudiantes formalmente matriculados "
            "en asignaturas de un semestre, mientras que los aspirantes que superaron el concurso de admisión se registran en `admision`.\n"
            "17. REGLA DE NIVEL ACADÉMICO / FORMACIÓN (tabla nivel): El nivel académico (Pregrado, Especialización, Maestría, Doctorado) "
            "NO es una columna de texto en la tabla programa (la columna 'programa.nivel' NO existe). Para filtrar o agrupar por "
            "nivel de formación, une OBLIGATORIAMENTE con la tabla nivel: `JOIN nivel AS n ON p.nivel_id = n.id` y utiliza la columna "
            "`n.nivel` (ej. `n.nivel = 'Pregrado'`, `n.nivel = 'Posgrado'` o `GROUP BY n.nivel`). Si se consulta un tipo específico "
            "de posgrado (Maestría, Doctorado, Especialización), usa `n.tipo_nivel`.\n"
            "18. REGLA DE LISTADOS Y DETALLES ANONIMIZADOS (CERO PII):\n"
            "    - NUNCA incluyas 'nombres', 'apellidos', 'documento', 'email', 'telefono' ni columnas de datos personales identificables. "
            "NUNCA unas la tabla 'persona' a menos que la consulta pida explícitamente una dimensión demográfica permitida como "
            "género ('pe.genero_id') o estrato ('pe.estrato_id').\n"
            "    - LISTA O DETALLE POR ESTUDIANTE / EGRESADO: Cuando el usuario pida una 'lista', 'listado' o 'detalle' de estudiantes "
            "o egresados (por ejemplo, con su PAPA o número de matrículas), identifica cada fila OBLIGATORIAMENTE mediante su llave subrogada "
            "anónima ('ha.id AS historia_academica_id' o 'e.id AS egreso_id'). NUNCA intentes proyectar nombres ni inventes columnas PII. "
            "Calcula las agregaciones por estudiante (ej. 'COUNT(DISTINCT m.id) AS numero_matriculas') y agrupa por 'ha.id' "
            "(junto con las columnas no agregadas proyectadas, como 'p.programa', 'ha.papa').\n"
            "19. JERARQUÍA DE ADMISIONES ESPECIALES Y REGLA DE DESAGREGACIÓN (`tipo_subacceso` vs `subacceso`):\n"
            "    - `tsa.tipo_subacceso` contiene ÚNICAMENTE la categoría macro general ('PAES', 'PEAMA', 'PAET', 'Regular').\n"
            "    - `sa.subacceso` y `sa.subtipo_subacceso` contienen las modalidades específicas desagregadas (ej. para PAES: "
            "'Víctimas del Conflicto Armado en Colombia', 'Integrantes de Comunidades Indígenas', 'Mejores Bachilleres de Población Negra, "
            "Afrocolombiana, Palenquera y Raizal', 'Mejores Bachilleres de Municipios Pobres', 'Mejores Bachilleres').\n"
            "    - Cuando el usuario filtre por 'PAES' (o 'PEAMA' o 'PAET') y pida desagregar 'por modalidad', 'por cada modalidad', "
            "'por tipo de PAES' o 'por subacceso', ESTÁ TERMINANTEMENTE PROHIBIDO agrupar por `tsa.tipo_subacceso` (eso colapsaría "
            "el resultado en una sola fila agregada); proyecta y agrupa obligatoriamente por `sa.subacceso` (y opcionalmente `sa.subtipo_subacceso`):\n"
            "      `SELECT sa.subacceso AS modalidad_paes, COUNT(DISTINCT a.id) AS total_admitidos FROM admision AS a JOIN historia_academica AS ha ON a.historia_academica_id = ha.id JOIN subacceso AS sa ON ha.subacceso_id = sa.id JOIN tipo_subacceso AS tsa ON sa.tipo_subacceso_id = tsa.id WHERE tsa.tipo_subacceso = 'PAES' AND a.convocatoria LIKE '2026-1%' GROUP BY sa.subacceso ORDER BY total_admitidos DESC;`.\n"
            "20. CONTEXTO INSTITUCIONAL OBLIGATORIO Y PROHIBICIÓN TOTAL DE COMENTARIOS SQL:\n"
            "    - PROHIBICIÓN DE COMENTARIOS: NUNCA incluyas comentarios SQL (`--` o `/* ... */`) en la sentencia SQL generada. "
            "Responde ÚNICAMENTE con código SQL ejecutable sin comentarios ni notas.\n"
            "    - CONTEXTO INSTITUCIONAL OBLIGATORIO (sede, facultad, programa):\n"
            "      * Si la consulta filtra por `programa` (`p.id = '...'` o `p.programa`), DEBES proyectar y agrupar obligatoriamente por "
            "`s.sede AS nombre_sede, f.facultad AS nombre_facultad, p.programa AS nombre_programa`, incluyendo los JOINs correspondientes "
            "(`programa -> facultad -> sede`: `JOIN facultad AS f ON p.facultad_id = f.id JOIN sede AS s ON f.sede_id = s.id`).\n"
            "      * Si la consulta filtra por `facultad`, DEBES proyectar y agrupar obligatoriamente por `s.sede, f.facultad`.\n"
            "      * Si la consulta filtra por `sede`, DEBES proyectar y agrupar obligatoriamente por `s.sede`.\n"
            "    - CERO CÓDIGOS INVENTADOS: Si el bloque de catálogo indica que Música es id='PRE242', usa obligatoriamente 'PRE242'. "
            "Está TERMINANTEMENTE PROHIBIDO inventar códigos como 'PRE213'."
        )

        prompt_parts = [
            system_rules,
            "\n### SUBESQUEMA DDL CONEXO Y RUTAS DE JOIN:\n" + ddl_context,
            "\n" + FEW_SHOT_EXAMPLES_DNPPR,
        ]
        if probed_values_context:
            prompt_parts.append(
                "\n### VALORES DE CATÁLOGO DETECTADOS PARA ESTA PREGUNTA (USAR EL `id` EXACTO DE PREGRADO DE LA SEDE SOLICITADA):\n"
                + probed_values_context
            )
        prompt_parts.append(f"\n### PREGUNTA DEL USUARIO:\n{question}")

        if previous_attempts:
            history_lines = ["\n### HISTORIAL DE INTENTOS PREVIOS FALLIDOS (CORREGIR OBLIGATORIAMENTE):"]
            for att in previous_attempts:
                history_lines.append(
                    f"- Intento #{att.attempt} SQL rechazado:\n```sql\n{att.generated_sql}\n```\n"
                    f"  Diagnóstico de error: {att.error_detail}"
                )
            history_lines.append(
                "\nADVERTENCIA ESTRICTA DE AUTOCORRECCIÓN: Está terminantemente PROHIBIDO volver a utilizar "
                "la columna o expresión inválida señalada arriba. Revisa con atención las columnas válidas indicadas "
                "en el diagnóstico y genera una NUEVA sentencia SQL corregida utilizando EXCLUSIVAMENTE columnas existentes (solo bloque ```sql ... ```):"
            )
            prompt_parts.append("\n".join(history_lines))
        else:
            prompt_parts.append("\n### SENTENCIA SQL (solo bloque ```sql ... ```):")

        return "\n".join(prompt_parts)

    def _call_ollama_generate(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        num_ctx: int = settings.SLM_NUM_CTX,
    ) -> str:
        """Invoca `POST {OLLAMA_BASE_URL}/api/generate` en el servidor local de Ollama."""
        url = f"{self.ollama_base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": -1,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "seed": 42,
            },
        }
        response = requests.post(url, json=payload, timeout=self.ollama_timeout)
        response.raise_for_status()
        data = response.json()
        return str(data.get("response", "")).strip()

    @classmethod
    def _analyze_dataset_for_synthesis(
        cls,
        question: str,
        executed_sql: str,
        rows: List[Dict[str, Any]],
        total_row_count: int,
    ) -> Dict[str, Any]:
        """
        Analiza deterministamente el conjunto de resultados y la consulta para determinar:
        1. Sujeto institucional de la población (egresados vs admitidos vs matriculados).
        2. Cifra total exacta de registros.
        3. Métricas estadísticas resumidas (PAPA, distribución de acceso, subacceso, etc.)
        evitando cualquier alucinación en el SLM de síntesis.
        """
        sql_lower = executed_sql.lower() if executed_sql else ""
        q_lower = question.lower() if question else ""

        # Detección determinista de la población objetivo
        if "egreso" in sql_lower or "egresad" in q_lower or "graduad" in q_lower:
            pop_name = "egresados"
            pop_label = "egresados / graduados (estudiantes con grado obtenido formalmente)"
            forbidden = "matriculados"
        elif "admision" in sql_lower or "admitid" in q_lower or "admision" in q_lower:
            pop_name = "admitidos"
            pop_label = "estudiantes admitidos"
            forbidden = "egresados"
        elif "matricula" in sql_lower or "matricul" in q_lower or "activo" in q_lower:
            pop_name = "matriculados"
            pop_label = "estudiantes matriculados"
            forbidden = "egresados"
        elif "reprobada" in sql_lower or "reprobada" in q_lower or "linea_acta" in sql_lower:
            pop_name = "asignaturas reprobadas"
            pop_label = "asignaturas reprobadas"
            forbidden = None
        else:
            pop_name = "estudiantes"
            pop_label = "estudiantes / registros académicos"
            forbidden = None

        stats_lines = [f"Total real de registros ({pop_name}) encontrados en la base de datos: {total_row_count}"]

        if rows:
            # Si hay columnas agregadas (ej. total_matriculados, total_estudiantes, etc.)
            agg_cols = [
                k for k in rows[0].keys()
                if any(p in k.lower() for p in ("total", "conteo", "cantidad", "count", "numero"))
            ]
            if agg_cols and len(rows) <= 5:
                for r in rows:
                    parts = [f"{k}: {r[k]}" for k in r.keys()]
                    stats_lines.append(f"Cifras agregadas: {', '.join(parts)}")

            # Estadísticas de PAPA
            papas = [float(r["papa"]) for r in rows if r.get("papa") is not None]
            if papas:
                stats_lines.append(
                    f"Estadísticas de PAPA en los registros: mínimo {min(papas)}, máximo {max(papas)}, promedio global {round(sum(papas)/len(papas), 2)}"
                )

            # Estadísticas de número de matrículas
            matriculas_counts = [
                int(r["numero_matriculas"]) for r in rows if r.get("numero_matriculas") is not None
            ]
            if matriculas_counts:
                stats_lines.append(
                    f"Rango de matrículas cursadas: entre {min(matriculas_counts)} y {max(matriculas_counts)} semestres matriculados"
                )

            # Distribución por tipo de acceso
            if "acceso" in rows[0]:
                acc_counts: Dict[str, int] = {}
                for r in rows:
                    k = str(r.get("acceso", "No especificado")).strip()
                    acc_counts[k] = acc_counts.get(k, 0) + 1
                acc_desc = ", ".join(f"{k} ({v})" for k, v in sorted(acc_counts.items(), key=lambda x: x[1], reverse=True)[:4])
                stats_lines.append(f"Distribución por tipo de acceso: {acc_desc}")

            # Distribución por modalidad de subacceso
            if "subacceso" in rows[0]:
                sub_counts: Dict[str, int] = {}
                for r in rows:
                    k = str(r.get("subacceso", "No especificado")).strip()
                    sub_counts[k] = sub_counts.get(k, 0) + 1
                sub_desc = ", ".join(f"{k} ({v})" for k, v in sorted(sub_counts.items(), key=lambda x: x[1], reverse=True)[:4])
                stats_lines.append(f"Distribución por modalidad de subacceso: {sub_desc}")

        return {
            "pop_name": pop_name,
            "pop_label": pop_label,
            "forbidden": forbidden,
            "stats_summary": "\n".join(stats_lines),
        }

    def synthesize_natural_language_answer(
        self,
        question: str,
        executed_sql: str,
        rows: List[Dict[str, Any]],
        total_row_count: int,
    ) -> str:
        """
        Paso 3 (Síntesis en Prosa Administrativa con `llama3.2:3b`, `temperature=0.2`):
        Genera una respuesta ejecutiva breve, clara y fiel a los datos recuperados (máximo 20 filas).
        Al final, anexa el desglose de filtros, agrupaciones, conteos y métricas aplicadas
        para que el usuario no técnico comprenda con precisión qué se consultó.
        """
        explanation_box = self.query_explainer.explain_as_text(executed_sql) if executed_sql else ""

        if total_row_count == 0 or not rows:
            if explanation_box:
                return f"No se encontraron registros para los criterios consultados.\n\n{explanation_box}"
            return "No se encontraron registros para los criterios consultados."

        analysis = self._analyze_dataset_for_synthesis(
            question=question,
            executed_sql=executed_sql,
            rows=rows,
            total_row_count=total_row_count,
        )

        sample_rows = rows[:20]
        rows_json = json.dumps(sample_rows, ensure_ascii=False, indent=2)

        forbidden_rule = (
            f"- REGLA DE NO CONFUSIÓN: Está TERMINANTEMENTE PROHIBIDO usar la palabra '{analysis['forbidden']}' "
            f"o afirmar que son estudiantes {analysis['forbidden']}. Debes referirte a ellos exclusivamente como {analysis['pop_name']}.\n"
            if analysis.get("forbidden")
            else ""
        )

        prompt = (
            "Eres el sistema de informes estadísticos de la Dirección Nacional de Programas Curriculares "
            "de Pregrado (DNPPr) de la Universidad Nacional de Colombia.\n"
            "Redacta en tercera persona institucional objetiva. Presenta las cifras de forma clara, directa y estructurada.\n\n"
            "REGLAS ESTRICTAS DE FIDELIDAD CONCEPTUAL Y CIFRAS:\n"
            f"- POBLACIÓN CONSULTADA: La consulta corresponde a {analysis['pop_label']}. "
            f"Debes hablar EXCLUSIVAMENTE de {analysis['pop_name']}.\n"
            f"{forbidden_rule}"
            f"- TOTALES Y ESTADÍSTICAS REALES CALCULADAS:\n{analysis['stats_summary']}\n"
            "- PROHIBICIÓN DE CIFRAS EXTERNAS O ALUCINADAS: Utiliza ÚNICAMENTE las cifras y métricas contenidas en "
            "el resumen estadístico anterior y en la muestra de filas JSON. NUNCA inventes números totales distintos "
            f"al total real de {total_row_count} registros ({analysis['pop_name']}).\n"
            "- REGLAS ESTRICTAS DE ESTILO:\n"
            "  * PROHIBIDO usar encabezados o cierres de carta o correo (nunca uses 'Estimado/a', 'Atentamente', 'Se le informa', ni saludos).\n"
            "  * PROHIBIDO incluir emojis o símbolos decorativos (como 📌, ✅, 📊, 🔹, etc.). Usa únicamente texto claro y, si deseas resaltar cifras clave, utiliza negrita con **doble asterisco**.\n"
            "  * NUNCA menciones palabras como 'especialidad', 'maestría', 'doctorado' a menos que aparezcan textualmente en las columnas devueltas.\n"
            "  * No menciones detalles técnicos de SQL (como nombres de tablas, cláusulas LIMIT o sintaxis interna).\n\n"
            f"Pregunta original: {question}\n"
            f"Muestra de datos devueltos por la base de datos (JSON):\n{rows_json}\n\n"
            "Síntesis institucional objetiva:"
        )

        narrative = self._call_ollama_generate(
            model=self.synthesis_model,
            prompt=prompt,
            temperature=0.0,
            num_ctx=4096,
        )
        narrative = self._strip_emojis(narrative)

        if explanation_box:
            return f"{narrative}\n\n{explanation_box}"
        return narrative

    @staticmethod
    def _strip_emojis(text: str) -> str:
        """Elimina emojis y pictogramas Unicode para mantener un tono institucional sobrio."""
        if not text:
            return ""
        emoji_pattern = re.compile(
            "[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]+",
            flags=re.UNICODE,
        )
        cleaned = emoji_pattern.sub("", text)
        return re.sub(r" {2,}", " ", cleaned).strip()

    def _extract_subgraph_edges(self, tables: List[str]) -> List[Dict[str, str]]:
        """Extrae las aristas relacionales (FK) entre las tablas vinculadas para el diagrama de esquema."""
        if not tables or not hasattr(self.schema_linker, "graph"):
            return []
        subg = self.schema_linker.graph.subgraph(tables)
        edges: List[Dict[str, str]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for _, _, data in subg.edges(data=True):
            for rel in data.get("relationships", []):
                key = (
                    str(rel.get("source_table", "")),
                    str(rel.get("source_col", "")),
                    str(rel.get("target_table", "")),
                    str(rel.get("target_col", "")),
                )
                if key not in seen:
                    seen.add(key)
                    edges.append(
                        {
                            "source_table": key[0],
                            "source_col": key[1],
                            "target_table": key[2],
                            "target_col": key[3],
                        }
                    )
        return edges

    @classmethod
    def _normalize_period_expressions(cls, text: str) -> str:
        """
        Normaliza cualquier mención de periodo o cohorte semestral
        (ej. '2024-II', '2024 ii', '2024-1', '2024 1', '2024-1s', '2018 1')
        a la forma canónica oficial 'YYYY-1S' o 'YYYY-2S' (ej. '2024-1S').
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
    def _normalize_relative_temporal_expressions(cls, text: str) -> str:
        """
        Detecta expresiones temporales relativas como 'últimos N años', 'último año',
        'últimos N periodos', 'últimos N semestres' y calcula dinámicamente la ventana
        temporal con respecto a datetime.now().year.
        Anexa una guía temporal explícita para orientar la generación SQL.
        """
        if not text:
            return ""

        current_year = datetime.now().year
        lower_text = text.lower()
        if "graduado" in lower_text or "egresad" in lower_text:
            col_target = "periodo_grado"
        elif "admitid" in lower_text or "admision" in lower_text:
            col_target = "convocatoria"
        elif "apertura" in lower_text or "cohorte" in lower_text:
            col_target = "apertura"
        else:
            col_target = "periodo"

        match_n_years = re.search(r"\b[uú]ltimos?\s+(\d+)\s+a[ñn]os?\b", text, re.IGNORECASE)
        match_one_year = re.search(r"\b[uú]ltimo\s+a[ñn]o\b", text, re.IGNORECASE)
        match_n_periods = re.search(r"\b[uú]ltimos?\s+(\d+)\s+(?:periodos?|semestres?)\b", text, re.IGNORECASE)
        match_one_period = re.search(r"\b[uú]ltimo\s+(?:periodo|semestre)\b", text, re.IGNORECASE)

        if match_n_years:
            n = int(match_n_years.group(1))
            start_year = current_year - n + 1
            note = (
                f" (nota temporal: año actual es {current_year}; los últimos {n} años corresponden al "
                f"rango de años desde {start_year} hasta {current_year}, es decir, año >= '{start_year}', "
                f"filtrar por LEFT({col_target}, 4) >= '{start_year}' o {col_target} >= '{start_year}-1S')"
            )
            return f"{text}{note}"
        elif match_one_year:
            note = (
                f" (nota temporal: año actual es {current_year}; el último año corresponde a "
                f"año = '{current_year}', filtrar por LEFT({col_target}, 4) = '{current_year}' o "
                f"{col_target} LIKE '{current_year}%')"
            )
            return f"{text}{note}"
        elif match_n_periods:
            n = int(match_n_periods.group(1))
            note = (
                f" (nota temporal: año actual es {current_year}; ordenar por {col_target} DESC y limitar a los {n} periodos más recientes)"
            )
            return f"{text}{note}"
        elif match_one_period:
            note = (
                f" (nota temporal: año actual es {current_year}; ordenar por {col_target} DESC y limitar al periodo más reciente)"
            )
            return f"{text}{note}"

        return text

    def _resolve_conversational_context(
        self,
        question: str,
        user_id: Optional[str] = None,
        context_memory: Optional[Dict[str, Any]] = None,
        skip_clarification: bool = False,
    ) -> Tuple[str, bool, Optional[Dict[str, Any]]]:
        """
        Resuelve la memoria conversacional cuando el usuario responde a una ambigüedad previa:
        - Si se suministra `context_memory` explícito (ej. desde clic en la interfaz web).
        - Si existe un contexto pendiente en `self.conversation_memory[user_id]` y la respuesta
          es una selección de opción ('1', 'opcion 1', código 'PRE211', 'ninguna de las anteriores', etc.).
        Retorna:
          (pregunta_resuelta, skip_clarification_efectivo, info_entidad_forzada)
        """
        # Caso 1: context_memory provisto explícitamente en el request
        if context_memory:
            is_none = bool(context_memory.get("is_none_of_above"))
            selected_code = context_memory.get("selected_code") or context_memory.get("entity_id")
            entity_type = context_memory.get("entity_type") or "programa"
            entity_name = context_memory.get("entity_name")
            prev_q = context_memory.get("previous_question") or question

            if user_id and user_id in self.conversation_memory:
                self.conversation_memory.pop(user_id, None)

            if is_none:
                forced_info = {
                    "is_none_of_above": True,
                    "entity_type": entity_type,
                    "entity_name": entity_name,
                }
                return prev_q, True, forced_info
            elif selected_code:
                forced_info = {
                    "is_none_of_above": False,
                    "code": str(selected_code),
                    "entity_type": entity_type,
                    "entity_name": entity_name,
                }
                return question, True, forced_info

        # Caso 2: Memoria en sesión en memoria indexada por user_id
        if user_id and user_id in self.conversation_memory:
            saved = self.conversation_memory[user_id]
            if time.time() - saved.get("timestamp", 0) <= 1800:
                clarif = saved.get("clarification")
                orig_q = saved.get("original_question", question)
                clean_in = question.strip().lower()

                # ¿El usuario respondió "ninguna" / "ninguna de las anteriores"?
                if any(w in clean_in for w in ("ningun", "ninguna", "ninguno")):
                    self.conversation_memory.pop(user_id, None)
                    forced_info = {
                        "is_none_of_above": True,
                        "entity_type": getattr(clarif, "entity_type", "programa"),
                    }
                    return orig_q, True, forced_info

                # ¿El usuario ingresó un código específico (ej. "PRE211", "POS444", "201") o texto de opción?
                if clarif and hasattr(clarif, "options"):
                    for opt in clarif.options:
                        if opt.rephrased_question and (
                            opt.rephrased_question.strip().lower() == clean_in
                            or (len(clean_in) > 10 and clean_in in opt.rephrased_question.strip().lower())
                        ):
                            self.conversation_memory.pop(user_id, None)
                            if opt.is_none_of_above:
                                forced_info = {
                                    "is_none_of_above": True,
                                    "entity_type": getattr(clarif, "entity_type", "programa"),
                                }
                                return orig_q, True, forced_info
                            else:
                                forced_info = {
                                    "is_none_of_above": False,
                                    "code": opt.code,
                                    "entity_type": opt.entity_type or "programa",
                                    "entity_name": opt.entity_name,
                                    "level": opt.level,
                                    "sede": opt.sede,
                                }
                                return opt.rephrased_question, True, forced_info

                    for opt in clarif.options:
                        if opt.code and opt.code.lower() in clean_in:
                            self.conversation_memory.pop(user_id, None)
                            forced_info = {
                                "is_none_of_above": False,
                                "code": opt.code,
                                "entity_type": opt.entity_type or "programa",
                                "entity_name": opt.entity_name,
                                "level": opt.level,
                                "sede": opt.sede,
                            }
                            return opt.rephrased_question, True, forced_info

                    # ¿El usuario seleccionó por número de opción (ej. "1", "opción 1", "la 1", "primera")?
                    num_match = re.search(r"\b([1-9])\b", clean_in)
                    if num_match:
                        idx = int(num_match.group(1)) - 1
                        if 0 <= idx < len(clarif.options):
                            opt = clarif.options[idx]
                            self.conversation_memory.pop(user_id, None)
                            if opt.is_none_of_above:
                                forced_info = {
                                    "is_none_of_above": True,
                                    "entity_type": getattr(clarif, "entity_type", "programa"),
                                }
                                return orig_q, True, forced_info
                            else:
                                forced_info = {
                                    "is_none_of_above": False,
                                    "code": opt.code,
                                    "entity_type": opt.entity_type or "programa",
                                    "entity_name": opt.entity_name,
                                    "level": opt.level,
                                    "sede": opt.sede,
                                }
                                return opt.rephrased_question, True, forced_info

                    # ¿El usuario mencionó el nivel específico (ej. "pregrado", "posgrado", "maestría")?
                    for opt in clarif.options:
                        if opt.level and opt.level.lower() in clean_in:
                            self.conversation_memory.pop(user_id, None)
                            forced_info = {
                                "is_none_of_above": False,
                                "code": opt.code,
                                "entity_type": opt.entity_type or "programa",
                                "entity_name": opt.entity_name,
                                "level": opt.level,
                                "sede": opt.sede,
                            }
                            return opt.rephrased_question, True, forced_info

        return question, skip_clarification, None

    def process_question(
        self,
        question: str,
        synthesize_answer: bool = True,
        max_attempts: Optional[int] = None,
        role: str = "auditor",
        skip_clarification: bool = False,
        user_id: Optional[str] = "dnppr_analyst",
        context_memory: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> QueryResponse:
        """
        Ejecuta el flujo completo de traducción NL2SQL, validación AST, ejecución en MariaDB,
        bucle de autocorrección (hasta `max_attempts` intentos) y síntesis administrativa.
        """
        def _emit(event_type: str, **payload: Any) -> None:
            if progress_callback is not None:
                progress_callback({"type": event_type, **payload})

        t_start = time.perf_counter()
        limit_attempts = max_attempts or self.max_attempts

        # Resolución de memoria conversacional para desambiguación interactiva
        (
            resolved_question,
            effective_skip_clarification,
            forced_info,
        ) = self._resolve_conversational_context(
            question=question,
            user_id=user_id,
            context_memory=context_memory,
            skip_clarification=skip_clarification,
        )
        clean_question = self._normalize_period_expressions(resolved_question.strip())

        # Paso 1: Vinculación Semántica y Reparación de Conectividad en Grafo
        _emit(
            "stage_start",
            id="schema_linking",
            label="Vinculación de esquema en grafo relacional (ChromaDB + NetworkX)",
        )
        t_sl_start = time.perf_counter()
        retrieved_schema = self.schema_linker.retrieve(clean_question)
        schema_linking_ms = round((time.perf_counter() - t_sl_start) * 1000.0, 2)

        ddl_context = retrieved_schema.ddl_context
        retrieved_tables = retrieved_schema.tables
        _emit(
            "stage_end",
            id="schema_linking",
            status="done",
            duration_ms=schema_linking_ms,
            detail=f"{len(retrieved_tables)} tablas vinculadas",
        )

        # Paso 1b: Sondeo Activo de Catálogos (Active Value Grounding con Fuzzy Matching)
        _emit(
            "stage_start",
            id="value_probing",
            label="Sondeo activo de catálogos oficiales en MariaDB (Value Grounding)",
        )
        t_vp_start = time.perf_counter()
        (
            probed_values_context,
            probed_matches,
            clarification_payload,
            detected_tables,
        ) = self.value_prober.probe_entities_with_details(
            clean_question,
            retrieved_tables,
            skip_clarification=effective_skip_clarification,
        )
        value_probing_ms = round((time.perf_counter() - t_vp_start) * 1000.0, 2)
        _emit(
            "stage_end",
            id="value_probing",
            status="done",
            duration_ms=value_probing_ms,
            detail=f"{len(probed_matches)} coincidencias en catálogo",
        )

        # Inyección incondicional de tablas maestras coincidentes en linked_schema y DDL
        extra_tables_needed: List[str] = [t for t in detected_tables if t not in retrieved_tables]
        if any("programa:" in m for m in probed_matches) and "programa" not in retrieved_tables and "programa" not in extra_tables_needed:
            extra_tables_needed.append("programa")
        if any("facultad:" in m for m in probed_matches) and "facultad" not in retrieved_tables and "facultad" not in extra_tables_needed:
            extra_tables_needed.append("facultad")
        if any("sede:" in m for m in probed_matches) and "sede" not in retrieved_tables and "sede" not in extra_tables_needed:
            extra_tables_needed.append("sede")

        # Expansión ascendente de jerarquía institucional en DDL context (programa -> facultad -> sede)
        if "programa" in retrieved_tables or "programa" in extra_tables_needed:
            for t in ("facultad", "sede"):
                if t not in retrieved_tables and t not in extra_tables_needed:
                    extra_tables_needed.append(t)
        if "facultad" in retrieved_tables or "facultad" in extra_tables_needed:
            if "sede" not in retrieved_tables and "sede" not in extra_tables_needed:
                extra_tables_needed.append("sede")

        # Aplicación de reglas y amarres derivados de memoria conversacional
        if forced_info:
            if forced_info.get("is_none_of_above"):
                etype = forced_info.get("entity_type", "programa")
                # Eliminar del bloque de sondeo cualquier sugerencia de ID para esta entidad rechazada
                clean_lines: List[str] = []
                skip_block = False
                for line in probed_values_context.split("\n"):
                    if f"Catálogo `{etype}`" in line or f"Catálogo {etype}" in line:
                        skip_block = True
                        continue
                    if skip_block and line.strip().startswith("-- Catálogo"):
                        skip_block = False
                    if not skip_block:
                        clean_lines.append(line)
                probed_values_context = "\n".join(clean_lines).strip()

                none_rule = (
                    f"-- REGLA VINCULANTE DE DESAMBIGUACIÓN (NINGUNA DE LAS ANTERIORES):\n"
                    f"-- El usuario rechazó las opciones específicas de catálogo y seleccionó 'Ninguna de las anteriores'.\n"
                    f"-- ESTÁ TERMINANTEMENTE PROHIBIDO filtrar por un código o ID específico de {etype} (ej. {etype}.id = '...'). NUNCA uses 'PRE211' ni ningún ID de programa.\n"
                    f"-- En su lugar, debes filtrar OBLIGATORIAMENTE usando LIKE descriptivo sobre el nombre textual "
                    f"(ej. `p.programa LIKE '%nutricion%'`) o no agregues restricciones de {etype}."
                )
                probed_values_context = (probed_values_context + "\n" + none_rule).strip()
            elif forced_info.get("code") and forced_info.get("entity_type") != "temporal":
                code = forced_info["code"]
                etype = forced_info.get("entity_type", "programa")
                ename = forced_info.get("entity_name", "")
                level_name = forced_info.get("level")
                sede_name = forced_info.get("sede")
                id_col = "p.id" if etype == "programa" else ("f.id" if etype == "facultad" else "id")
                confirmed_rule = (
                    f"-- VALOR REAL CONFIRMADO POR EL USUARIO EN DESAMBIGUACIÓN (FILTRAR OBLIGATORIAMENTE POR ESTE ID EXACTO):\n"
                    f"-- Catálogo `{etype}`: id='{code}', {etype}='{ename}'"
                    f"{', nivel=' + repr(level_name) if level_name else ''}"
                    f"{', sede=' + repr(sede_name) if sede_name else ''}\n"
                    f"-- REGLA VINCULANTE: En la cláusula WHERE, filtra obligatoriamente por `{id_col} = '{code}'`."
                )
                if probed_values_context:
                    probed_values_context = confirmed_rule + "\n" + probed_values_context
                else:
                    probed_values_context = "-- VALORES REALES ENCONTRADOS EN LA BASE DE DATOS:\n" + confirmed_rule
                probed_matches.append(f"{etype} (confirmado): {ename} (id='{code}')")
                if etype not in extra_tables_needed and etype not in retrieved_tables:
                    extra_tables_needed.append(etype)
            elif forced_info.get("entity_type") == "temporal":
                temporal_range = forced_info.get("code", "")
                confirmed_rule = (
                    f"-- RANGO TEMPORAL CONFIRMADO POR EL USUARIO EN DESAMBIGUACIÓN:\n"
                    f"-- El usuario confirmó el rango de años '{temporal_range}'.\n"
                    f"-- Para filtrar o agrupar por año sobre columnas de periodo VARCHAR (como periodo_grado, periodo, apertura), "
                    f"usa OBLIGATORIAMENTE `LEFT(columna, 4)` sobre dicho rango (ej. `LEFT(e.periodo_grado, 4) BETWEEN '...' AND '...'`)."
                )
                if probed_values_context:
                    probed_values_context = confirmed_rule + "\n" + probed_values_context
                else:
                    probed_values_context = "-- VALORES REALES ENCONTRADOS EN LA BASE DE DATOS:\n" + confirmed_rule
                probed_matches.append(f"temporal (confirmado): {temporal_range}")

        if extra_tables_needed:
            _emit(
                "stage_start",
                id="graph_repair",
                label="Reparación topológica de conectividad en grafo NetworkX",
            )
            t_gr_start = time.perf_counter()
            all_tables = list(dict.fromkeys(retrieved_tables + extra_tables_needed))
            connected_tables, bridge_tables = self.schema_linker.repair_subgraph_connectivity(
                seed_tables=all_tables, query=clean_question
            )
            retrieved_tables = connected_tables
            ddl_context = self.schema_linker.serialize_subgraph_ddl(retrieved_tables)
            _emit(
                "stage_end",
                id="graph_repair",
                status="done",
                duration_ms=round((time.perf_counter() - t_gr_start) * 1000.0, 2),
                detail=f"{len(retrieved_tables)} tablas conectadas",
            )

        # Desambiguación Interactiva (Human-in-the-Loop)
        if clarification_payload is not None:
            if user_id:
                self.conversation_memory[user_id] = {
                    "original_question": clean_question,
                    "clarification": clarification_payload,
                    "timestamp": time.time(),
                }
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            pipe_trace: Optional[PipelineTrace] = None
            if role == "auditor":
                reduction_pct = round((1.0 - (len(retrieved_tables) / 25.0)) * 100.0, 1)
                pipe_trace = PipelineTrace(
                    normalized_question=clean_question,
                    vector_candidates=[
                        {"table": t, "similarity": round(float(s), 4)}
                        for t, s in retrieved_schema.similarity_scores.items()
                    ],
                    bridge_tables=retrieved_schema.bridge_tables,
                    schema_reduction_pct=reduction_pct,
                    value_probing_matches=probed_matches,
                    ast_validation={},
                    timings_ms={
                        "schema_linking_ms": schema_linking_ms,
                        "value_probing_ms": value_probing_ms,
                        "sql_generation_and_ast_ms": 0.0,
                        "db_execution_ms": 0.0,
                        "synthesis_ms": 0.0,
                    },
                    schema_edges=self._extract_subgraph_edges(retrieved_tables),
                )
            return QueryResponse(
                question=question,
                sql="",
                columns=[],
                rows=[],
                row_count=0,
                natural_language_answer=clarification_payload.message,
                retrieved_tables=retrieved_tables,
                attempts=[],
                latency_ms=elapsed_ms,
                role=role,
                pipeline_trace=pipe_trace,
                needs_clarification=True,
                clarification=clarification_payload,
            )

        # Si no hubo ambigüedad interactiva (o skip_clarification=True), aplicar
        # la normalización temporal relativa si la consulta aún contiene expresiones relativas.
        clean_question = self._normalize_relative_temporal_expressions(clean_question)

        attempts_trace: List[AttemptTrace] = []
        final_sql: str = ""
        final_columns: List[str] = []
        final_rows: List[Dict[str, Any]] = []
        execution_succeeded = False
        last_valid_validation = None
        total_sql_gen_ast_time = 0.0
        total_db_exec_time = 0.0

        # Paso 2: Generación SQL + Bucle de Auto-Corrección (Self-Correction Loop)
        for attempt_idx in range(1, limit_attempts + 1):
            gen_label = (
                f"Generación SQL determinista (Qwen2.5-Coder:7B) — Intento {attempt_idx}"
                if attempt_idx == 1
                else f"Autocorrección SQL por retroalimentación (Qwen2.5-Coder:7B) — Intento {attempt_idx}"
            )
            _emit("stage_start", id=f"sql_gen_{attempt_idx}", label=gen_label)
            t_sql_start = time.perf_counter()
            prompt = self._build_sql_generation_prompt(
                question=clean_question,
                ddl_context=ddl_context,
                probed_values_context=probed_values_context,
                previous_attempts=attempts_trace if attempts_trace else None,
            )
            raw_llm_output = self._call_ollama_generate(
                model=self.sql_model,
                prompt=prompt,
                temperature=0.0,
                num_ctx=settings.SLM_NUM_CTX,
            )
            extracted_sql = self.sql_validator.extract_clean_sql(raw_llm_output)
            gen_ms = round((time.perf_counter() - t_sql_start) * 1000.0, 2)
            _emit("stage_end", id=f"sql_gen_{attempt_idx}", status="done", duration_ms=gen_ms)

            # 2a. Validación estática AST con SQLGlot
            _emit(
                "stage_start",
                id=f"ast_val_{attempt_idx}",
                label=f"Validación estática AST y catálogo (SQLGlot) — Intento {attempt_idx}",
            )
            t_ast_start = time.perf_counter()
            allow_prog_like = bool(forced_info and forced_info.get("is_none_of_above"))
            validation = self.sql_validator.validate(
                raw_llm_output,
                allow_program_like=allow_prog_like,
                question=clean_question,
            )

            # Auto-reparación determinista del AST si únicamente falta el contexto institucional
            if not validation.is_valid and validation.error_type == "MISSING_INSTITUTIONAL_CONTEXT":
                repaired_sql = self.sql_validator.repair_institutional_context(raw_llm_output or extracted_sql)
                if repaired_sql:
                    repaired_val = self.sql_validator.validate(
                        repaired_sql,
                        allow_program_like=allow_prog_like,
                        question=clean_question,
                    )
                    if repaired_val.is_valid and repaired_val.sanitized_sql:
                        validation = repaired_val
                        raw_llm_output = repaired_sql
                        extracted_sql = repaired_sql

            if not validation.is_valid or not validation.sanitized_sql:
                ast_ms = round((time.perf_counter() - t_ast_start) * 1000.0, 2)
                total_sql_gen_ast_time += (time.perf_counter() - t_sql_start)
                err_msg = f"[{validation.error_type}] {validation.error_message}"
                _emit(
                    "stage_end",
                    id=f"ast_val_{attempt_idx}",
                    status="error",
                    duration_ms=ast_ms,
                    detail=err_msg,
                )
                attempts_trace.append(
                    AttemptTrace(
                        attempt=attempt_idx,
                        generated_sql=extracted_sql or raw_llm_output,
                        status="AST_REJECTED",
                        error_detail=err_msg,
                    )
                )
                continue

            last_valid_validation = validation
            sanitized_sql = validation.sanitized_sql

            # 2a.2 Compuerta determinista de verificación de existencia de IDs en MariaDB y no-asunción de sede
            id_validation = self.sql_validator.verify_filter_ids_exist(
                sanitized_sql, self.db_executor, question=clean_question
            )
            ast_ms = round((time.perf_counter() - t_ast_start) * 1000.0, 2)
            total_sql_gen_ast_time += (time.perf_counter() - t_sql_start)
            if not id_validation.is_valid:
                err_msg = f"[{id_validation.error_type}] {id_validation.error_message}"
                _emit(
                    "stage_end",
                    id=f"ast_val_{attempt_idx}",
                    status="error",
                    duration_ms=ast_ms,
                    detail=err_msg,
                )
                attempts_trace.append(
                    AttemptTrace(
                        attempt=attempt_idx,
                        generated_sql=sanitized_sql,
                        status="AST_REJECTED",
                        error_detail=err_msg,
                    )
                )
                continue
            _emit(
                "stage_end",
                id=f"ast_val_{attempt_idx}",
                status="done",
                duration_ms=ast_ms,
                detail="AST válido",
            )

            # 2b. Ejecución en MariaDB (modo solo lectura dnppr_readonly)
            _emit(
                "stage_start",
                id=f"db_exec_{attempt_idx}",
                label=f"Ejecución en MariaDB (rol solo lectura) — Intento {attempt_idx}",
            )
            t_db_start = time.perf_counter()
            try:
                cols, rows = self.db_executor.execute_query(sanitized_sql)
                db_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)
                total_db_exec_time += (time.perf_counter() - t_db_start)
                _emit(
                    "stage_end",
                    id=f"db_exec_{attempt_idx}",
                    status="done",
                    duration_ms=db_ms,
                    detail=f"{len(rows)} filas recuperadas",
                )
                attempts_trace.append(
                    AttemptTrace(
                        attempt=attempt_idx,
                        generated_sql=sanitized_sql,
                        status="SUCCESS",
                        error_detail=None,
                    )
                )
                final_sql = sanitized_sql
                final_columns = cols
                final_rows = rows
                execution_succeeded = True
                break
            except (pymysql.err.OperationalError, pymysql.err.ProgrammingError, pymysql.err.InternalError) as db_exc:
                db_ms = round((time.perf_counter() - t_db_start) * 1000.0, 2)
                total_db_exec_time += (time.perf_counter() - t_db_start)
                err_msg = f"[MARIADB_ERROR] {db_exc}"
                _emit(
                    "stage_end",
                    id=f"db_exec_{attempt_idx}",
                    status="error",
                    duration_ms=db_ms,
                    detail=err_msg,
                )
                attempts_trace.append(
                    AttemptTrace(
                        attempt=attempt_idx,
                        generated_sql=sanitized_sql,
                        status="DB_ERROR",
                        error_detail=err_msg,
                    )
                )

        if not execution_succeeded:
            last_error = attempts_trace[-1].error_detail if attempts_trace else "Error desconocido"
            raise RuntimeError(
                f"El motor NL2SQL agotó los {limit_attempts} intentos de autocorrección. "
                f"Último diagnóstico: {last_error}"
            )

        # Paso 3: Síntesis en Prosa Administrativa con Llama-3.2:3B
        nl_answer: Optional[str] = None
        synthesis_ms = 0.0
        if synthesize_answer:
            _emit(
                "stage_start",
                id="synthesis",
                label="Síntesis narrativa institucional (Llama-3.2:3B)",
            )
            t_syn_start = time.perf_counter()
            nl_answer = self.synthesize_natural_language_answer(
                question=clean_question,
                executed_sql=final_sql,
                rows=final_rows,
                total_row_count=len(final_rows),
            )
            synthesis_ms = round((time.perf_counter() - t_syn_start) * 1000.0, 2)
            _emit("stage_end", id="synthesis", status="done", duration_ms=synthesis_ms)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        # Telemetría de Observabilidad (PipelineTrace) para Rol Auditor
        pipeline_trace: Optional[PipelineTrace] = None
        if role == "auditor":
            reduction_pct = round((1.0 - (len(retrieved_tables) / 25.0)) * 100.0, 1)
            ast_details: Dict[str, Any] = {}
            if last_valid_validation:
                ast_details = {
                    "is_valid": last_valid_validation.is_valid,
                    "root_node": last_valid_validation.root_node,
                    "tables": last_valid_validation.tables,
                    "columns": last_valid_validation.columns,
                    "has_pii": False,
                    "has_limit": True,
                }
            pipeline_trace = PipelineTrace(
                normalized_question=clean_question,
                vector_candidates=[
                    {"table": t, "similarity": round(float(s), 4)}
                    for t, s in retrieved_schema.similarity_scores.items()
                ],
                bridge_tables=retrieved_schema.bridge_tables,
                schema_reduction_pct=reduction_pct,
                value_probing_matches=probed_matches,
                ast_validation=ast_details,
                timings_ms={
                    "schema_linking_ms": schema_linking_ms,
                    "value_probing_ms": value_probing_ms,
                    "sql_generation_and_ast_ms": round(total_sql_gen_ast_time * 1000.0, 2),
                    "db_execution_ms": round(total_db_exec_time * 1000.0, 2),
                    "synthesis_ms": synthesis_ms,
                },
                schema_edges=self._extract_subgraph_edges(retrieved_tables),
            )

        if execution_succeeded and user_id and user_id in self.conversation_memory:
            self.conversation_memory.pop(user_id, None)

        query_criteria = self.query_explainer.explain_to_dict(final_sql) if final_sql else None

        return QueryResponse(
            question=question,
            sql=final_sql,
            columns=final_columns,
            rows=final_rows,
            row_count=len(final_rows),
            natural_language_answer=nl_answer,
            query_criteria=query_criteria,
            retrieved_tables=retrieved_tables,
            attempts=attempts_trace,
            latency_ms=elapsed_ms,
            role=role,
            pipeline_trace=pipeline_trace,
            needs_clarification=False,
            clarification=None,
        )

    def run(
        self,
        request: QueryRequest,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> QueryResponse:
        """Ejecuta una solicitud tipada `QueryRequest`."""
        return self.process_question(
            question=request.question,
            synthesize_answer=request.synthesize_answer,
            max_attempts=request.max_retries,
            role=request.role,
            skip_clarification=request.skip_clarification,
            user_id=request.user_id,
            context_memory=request.context_memory,
            progress_callback=progress_callback,
        )
