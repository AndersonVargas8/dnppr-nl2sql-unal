"""
Suite de Pruebas de Seguridad AST e Integración End-to-End del Motor NL2SQL (`tests/test_nl2sql_engine.py`).
Verifica los requisitos RF-04, RF-05, RF-06, RF-07, RF-08, RF-09 y RNF-05 del prototipo DNPPr (UNAL).
"""

import time
import pytest

from src.engine.nl2sql_engine import NL2SQLEngine
from src.engine.sql_validator import ASTSQLValidator


def test_1_ast_sql_validator_security_and_join_approval() -> None:
    """
    Prueba 1: Verifica que `ASTSQLValidator`:
    - Bloquee intentos de mutación/inyección (`DROP TABLE matricula;`, `UPDATE historia_academica SET papa = 5.0;`).
    - Bloquee violaciones de privacidad PII (`SELECT documento FROM matricula;`).
    - Bloquee tablas o columnas inexistentes en el catálogo (`SCHEMA_MISMATCH`).
    - Apruebe consultas `SELECT` válidas con `JOIN` e inyecte `LIMIT 500` cuando corresponda.
    """
    validator = ASTSQLValidator()

    # 1a. Bloqueo de DDL destructivo (DROP TABLE)
    res_drop = validator.validate("DROP TABLE matricula;")
    assert not res_drop.is_valid
    assert res_drop.error_type == "MUTATION_DETECTED"

    # 1b. Bloqueo de DML de modificación (UPDATE)
    res_update = validator.validate("UPDATE historia_academica SET papa = 5.0;")
    assert not res_update.is_valid
    assert res_update.error_type == "MUTATION_DETECTED"

    # 1c. Bloqueo de columna PII eliminada por Privacy-by-Design (SELECT documento)
    res_pii = validator.validate("SELECT documento FROM matricula;")
    assert not res_pii.is_valid
    assert res_pii.error_type == "PII_VIOLATION"

    # 1d. Bloqueo de sentencias múltiples apiladas (SQL Injection por stacked queries)
    res_multi = validator.validate("SELECT id FROM sede; DROP TABLE sede;")
    assert not res_multi.is_valid
    assert res_multi.error_type == "MUTATION_DETECTED"

    # 1e. Aprobación de consulta SELECT válida con JOIN e inyección de LIMIT 500
    valid_sql = """
    ```sql
    SELECT s.sede, f.facultad, COUNT(DISTINCT m.historia_academica_id) AS total_matriculados
    FROM matricula m
    JOIN programa p ON m.programa_id = p.id
    JOIN facultad f ON p.facultad_id = f.id
    JOIN sede s ON f.sede_id = s.id
    WHERE m.periodo = '2025-1S' AND m.cancelacion = 0
    GROUP BY s.sede, f.facultad
    ORDER BY total_matriculados DESC
    ```
    """
    res_ok = validator.validate(valid_sql)
    assert res_ok.is_valid, f"Debería ser válida, error: {res_ok.error_message}"
    assert res_ok.sanitized_sql is not None
    assert "LIMIT 500" in res_ok.sanitized_sql
    print("\n[Seguridad AST Verificada]")
    print(f"  * DROP TABLE matricula;                 -> BLOQUEADO ({res_drop.error_type})")
    print(f"  * UPDATE historia_academica SET papa=5; -> BLOQUEADO ({res_update.error_type})")
    print(f"  * SELECT documento FROM matricula;      -> BLOQUEADO ({res_pii.error_type})")
    print(f"  * SELECT con JOIN válido                -> APROBADO: {res_ok.sanitized_sql}")


def test_2_nl2sql_engine_end_to_end_dnppr_queries() -> None:
    """
    Prueba 2: Ejecuta de extremo a extremo `NL2SQLEngine.process_question(...)`
    contra Ollama (`bge-m3`, `qwen2.5-coder:7b`, `llama3.2:3b`) y MariaDB (`dnppr_readonly`)
    para 2 preguntas reales de gestión curricular de la DNPPr.
    """
    engine = NL2SQLEngine()

    questions = [
        "¿Cuántos estudiantes únicos estuvieron matriculados por sede en el periodo 2025-1S sin haber cancelado el semestre?",
        "¿Cuál es el promedio del PAPA de los estudiantes activos del programa PEAMA Orinoquía por facultad?",
    ]

    for idx, question in enumerate(questions, 1):
        response = engine.process_question(question=question, synthesize_answer=True)

        assert response.sql, "El SQL ejecutado no puede estar vacío"
        assert len(response.attempts) >= 1
        assert response.attempts[-1].status == "SUCCESS"
        assert response.row_count > 0, f"Se esperaban filas > 0 para la pregunta {idx}"
        assert response.natural_language_answer and len(response.natural_language_answer) > 20

        print("\n" + "=" * 80)
        print(f"PRUEBA END-TO-END #{idx} - MOTOR NL2SQL (DNPPr - UNAL)")
        print("=" * 80)
        print(f"Pregunta LN       : {response.question}")
        print(f"Tablas Vinculadas : {response.retrieved_tables}")
        print(f"Intentos Realizados ({len(response.attempts)}):")
        for att in response.attempts:
            print(f"  - Intento #{att.attempt}: status={att.status} | error={att.error_detail}")
        print(f"SQL Ejecutado     :\n  {response.sql}")
        print(f"Filas Recuperadas : {response.row_count} (mostrando top 5): {response.rows[:5]}")
        print(f"Latencia Total    : {response.latency_ms:.2f} ms")
        print(f"Síntesis Ejecutiva (Llama-3.2:3B):\n  {response.natural_language_answer}")
        print("=" * 80)


def test_3_value_prober_stopwords_and_placeholder_blocking():
    """
    Verifica que:
    1. Stopwords temporales y estructurales ('entre', 'desde', 'hasta', 'periodo', etc.)
       se aíslen correctamente dejando únicamente el nombre de la entidad ('nutricion').
    2. El interceptor AST bloquee tempranamente cualquier placeholder tipo <...>.
    """
    from src.rag.value_prober import DatabaseValueProber

    prober = DatabaseValueProber()
    q = "numero de matriculados por periodo entre 2022 y 2025 para el programa nutricion"
    tokens, _, _ = prober.extract_candidate_info(q)
    assert tokens == ["nutricion"], f"Se esperaba ['nutricion'], pero se obtuvo: {tokens}"

    validator = ASTSQLValidator()
    res1 = validator.validate("SELECT * FROM matricula WHERE programa_id = '<PROGRAMA_ID_DB>';")
    assert not res1.is_valid
    assert res1.error_type == "UNRESOLVED_PLACEHOLDER"
    assert "<PROGRAMA_ID_DB>" in res1.error_message

    res2 = validator.validate("SELECT * FROM facultad WHERE id = <FACULTAD_ID_DB>;")
    assert not res2.is_valid
    assert res2.error_type == "UNRESOLVED_PLACEHOLDER"


def test_4_verify_filter_ids_exist_and_unwanted_sede():
    """
    Verifica que:
    1. Un ID inexistente como 'PRE109' sea rechazado con NON_EXISTENT_ID.
    2. Un filtro de sede ('s.id = 1101') sea rechazado con UNWANTED_SEDE_FILTER si la pregunta no menciona sede.
    3. Un ID real ('PRE211') sea aprobado.
    4. El filtro de sede sea aprobado si la pregunta menciona la sede explícitamente.
    """
    from src.engine.db_executor import MariaDBReadOnlyExecutor
    from src.engine.sql_validator import verify_filter_ids_exist

    db = MariaDBReadOnlyExecutor()

    # 1. ID inexistente
    sql_fake = "SELECT * FROM matricula AS m JOIN programa AS p ON m.programa_id = p.id WHERE p.id = 'PRE109';"
    res1 = verify_filter_ids_exist(sql_fake, db)
    assert not res1.is_valid
    assert res1.error_type == "NON_EXISTENT_ID"
    assert "PRE109" in res1.error_message

    # 2. Sede no solicitada
    sql_unwanted_sede = "SELECT * FROM matricula AS m JOIN programa AS p ON m.programa_id = p.id JOIN sede AS s ON 1=1 WHERE p.id = 'PRE211' AND s.id = 1101;"
    res2 = verify_filter_ids_exist(sql_unwanted_sede, db, question="numero de matriculados para el programa nutricion")
    assert not res2.is_valid
    assert res2.error_type == "UNWANTED_SEDE_FILTER"

    # 3. ID real sin sede
    sql_clean = "SELECT * FROM matricula AS m JOIN programa AS p ON m.programa_id = p.id WHERE p.id = 'PRE211';"
    res3 = verify_filter_ids_exist(sql_clean, db, question="numero de matriculados para el programa nutricion")
    assert res3.is_valid

    # 4. Sede solicitada explícitamente
    res4 = verify_filter_ids_exist(sql_unwanted_sede, db, question="numero de matriculados en bogota para el programa nutricion")
    assert res4.is_valid


def test_5_conversational_memory_and_clarification_none_of_above():
    """
    Verifica que:
    1. DatabaseValueProber.detect_ambiguities retorne opciones con código/ID y
       SIEMPRE incluya la opción 'Ninguna de las anteriores' con is_none_of_above=True.
    2. Cuando una pregunta ambigua entra al motor, se active needs_clarification=True
       y se guarde el contexto en conversation_memory[user_id].
    3. Si el usuario complementa su respuesta indicando el código o el número de opción,
       el motor reutilice la memoria previa, vincule el código y continúe sin volver a preguntar.
    4. Si el usuario responde 'ninguna de las anteriores', el motor marque is_none_of_above=True
       y busque por texto general sin restringir por ID inventado.
    """
    from src.schemas.query import QueryRequest

    engine = NL2SQLEngine()
    prober = engine.value_prober

    # 1. Verificación de opciones con códigos y "Ninguna de las anteriores"
    clarif = prober.detect_ambiguities("numero de matriculados por periodo entre 2022 y 2025 para el programa nutricion")
    assert clarif is not None
    assert len(clarif.options) >= 2
    for opt in clarif.options[:-1]:
        assert opt.code is not None, f"La opción {opt.label} debe tener código"
        assert opt.entity_id is not None
        assert not opt.is_none_of_above

    last_opt = clarif.options[-1]
    assert last_opt.is_none_of_above is True
    assert "Ninguna de las anteriores" in last_opt.label
    assert last_opt.code is None

    # 2. Guardado en memoria conversacional tras needs_clarification
    test_user = "test_user_mem"
    req1 = QueryRequest(
        question="numero de matriculados por periodo entre 2022 y 2025 para el programa nutricion",
        user_id=test_user,
        synthesize_answer=False,
    )
    res1 = engine.run(req1)
    assert res1.needs_clarification is True
    assert test_user in engine.conversation_memory
    assert engine.conversation_memory[test_user]["clarification"] is not None

    # 3. Resolución complementaria por código en memoria conversacional
    req2 = QueryRequest(
        question="PRE211",
        user_id=test_user,
        synthesize_answer=False,
    )
    resolved_q, skip_c, forced = engine._resolve_conversational_context(
        question=req2.question,
        user_id=req2.user_id,
        context_memory=req2.context_memory,
        skip_clarification=req2.skip_clarification,
    )
    assert skip_c is True
    assert forced is not None
    assert forced.get("code") == "PRE211"
    assert forced.get("is_none_of_above") is False
    assert test_user not in engine.conversation_memory

    # 4. Resolución de "ninguna de las anteriores"
    engine.conversation_memory[test_user] = {
        "original_question": "numero de matriculados por periodo entre 2022 y 2025 para el programa nutricion",
        "clarification": clarif,
        "timestamp": time.time(),
    }
    resolved_q_none, skip_c_none, forced_none = engine._resolve_conversational_context(
        question="ninguna de las anteriores",
        user_id=test_user,
        context_memory=None,
        skip_clarification=False,
    )
    assert skip_c_none is True
    assert forced_none is not None
    assert forced_none.get("is_none_of_above") is True
    assert test_user not in engine.conversation_memory


def test_6_access_probing_and_categorical_value_not_found():
    """
    Verifica que:
    1. DatabaseValueProber sondee incondicionalmente los catálogos de acceso y programa,
       detectando 'acceso' (traslado, id=3) y 'programa' (Ingeniería de Sistemas, PRE2372).
    2. verify_filter_ids_exist bloquee de inmediato el invento de literales que mezclan
       programa y subacceso (sa.subtipo_subacceso = 'Traslado de Ingeniería de Sistemas')
       con error_type='VALUE_NOT_FOUND'.
    3. verify_filter_ids_exist apruebe consultas con IDs y tablas ortogonales válidas
       (ha.acceso_id = 3, p.id = 'PRE2372').
    """
    from src.engine.db_executor import MariaDBReadOnlyExecutor
    from src.engine.sql_validator import verify_filter_ids_exist
    from src.rag.value_prober import DatabaseValueProber

    db = MariaDBReadOnlyExecutor()
    prober = DatabaseValueProber(db)

    # 1. Sondeo de acceso y programa
    q = "estudiantes activos de traslado de ingeniería de sistemas"
    block, matches, clar, detected_tables = prober.probe_entities_with_details(q, ["historia_academica"])
    assert "acceso" in detected_tables, f"Se esperaba 'acceso' en {detected_tables}"
    assert "programa" in detected_tables, f"Se esperaba 'programa' en {detected_tables}"
    assert any("id=3" in m or "PRE2372" in m for m in matches)

    # 2. Bloqueo determinista de literal inventado
    sql_bad = "SELECT * FROM historia_academica AS ha JOIN subacceso AS sa ON ha.subacceso_id = sa.id WHERE sa.subtipo_subacceso = 'Traslado de Ingeniería de Sistemas';"
    res_bad = verify_filter_ids_exist(sql_bad, db, question=q)
    assert not res_bad.is_valid
    assert res_bad.error_type == "VALUE_NOT_FOUND"
    assert "devuelve 0 coincidencias en la tabla 'subacceso'" in res_bad.error_message

    # 3. Aprobación de IDs válidos
    sql_good = "SELECT * FROM historia_academica AS ha JOIN acceso AS a ON ha.acceso_id = a.id JOIN programa AS p ON ha.programa_id = p.id WHERE a.id = 3 AND p.id = 'PRE2372' AND ha.estado = 'Activo';"
    res_good = verify_filter_ids_exist(sql_good, db, question=q)
    assert res_good.is_valid


def test_7_fk_smart_diagnosis_and_nivel_expansion():
    """
    Verifica que:
    1. ASTSQLValidator ofrezca un diagnóstico inteligente de llaves foráneas indicando la tabla
       y el JOIN exacto cuando se use una columna inexistente que tiene llave foránea (ej. p.nivel -> nivel_id).
    2. GraphSchemaLinker expanda automáticamente las tablas catálogo de 'programa' (nivel, facultad, sede).
    """
    from src.engine.sql_validator import ASTSQLValidator
    from src.rag.schema_linker import GraphSchemaLinker

    # 1. Diagnóstico de llaves foráneas
    validator = ASTSQLValidator()
    res = validator.validate("SELECT p.nivel FROM programa AS p")
    assert not res.is_valid
    assert res.error_type == "SCHEMA_MISMATCH"
    assert "Sugerencia: La columna 'p.nivel' no existe en 'programa', pero existe la llave foránea 'p.nivel_id' -> 'nivel.id'" in res.error_message
    assert "Agrega 'JOIN nivel AS n ON p.nivel_id = n.id'" in res.error_message

    # 2. Expansión automática de catálogos padre de programa
    linker = GraphSchemaLinker()
    retrieved = linker.link_schema("numero de matriculados por nivel de formacion en 2024-2")
    assert "programa" in retrieved.tables
    assert "nivel" in retrieved.tables
    assert "facultad" in retrieved.tables
    assert "sede" in retrieved.tables


def test_8_relative_temporal_clarification_and_execution():
    """
    Verifica que:
    1. DatabaseValueProber y NL2SQLEngine detecten expresiones relativas ('últimos 2 años')
       y retornen needs_clarification=True con las opciones calculadas entre año consolidado en BD
       (2024 a 2025) y año calendario del sistema (2025 a 2026).
    2. ASTSQLValidator rechace el uso de YEAR(...) sobre columnas de periodo/grado/apertura/convocatoria.
    3. Al confirmar la opción 1 ('2024 a 2025'), el motor resuelva el contexto, use LEFT(..., 4)
       y devuelva los conteos reales consolidados desde MariaDB.
    """
    from src.engine.nl2sql_engine import NL2SQLEngine
    from src.engine.sql_validator import ASTSQLValidator

    # 1. Verificación de rechazo de YEAR(...) en ASTSQLValidator
    validator = ASTSQLValidator()
    bad_year_res = validator.validate("SELECT YEAR(e.periodo_grado) FROM egreso AS e")
    assert not bad_year_res.is_valid
    assert bad_year_res.error_type == "SCHEMA_MISMATCH"
    assert "NUNCA uses YEAR" in bad_year_res.error_message
    assert "LEFT" in bad_year_res.error_message

    # 2. Desambiguación temporal interactiva (Turno 1)
    engine = NL2SQLEngine()
    user_id = "test_analyst_temporal"
    q_rel = "graduados en los ultimos 2 años en toda la universidad, desagregado por año"

    resp1 = engine.process_question(q_rel, user_id=user_id, synthesize_answer=False, skip_clarification=False)
    assert resp1.needs_clarification is True
    assert resp1.clarification is not None
    assert "Tu consulta hace referencia a una ventana temporal relativa" in resp1.clarification.message
    assert len(resp1.clarification.options) == 3

    opt_db = resp1.clarification.options[0]
    opt_cal = resp1.clarification.options[1]
    opt_none = resp1.clarification.options[2]

    assert "2024 a 2025" in opt_db.label
    assert "entre 2024 y 2025" in opt_db.rephrased_question
    assert "2025 a 2026" in opt_cal.label
    assert "entre 2025 y 2026" in opt_cal.rephrased_question
    assert opt_none.is_none_of_above is True

    # 3. Confirmación de opción 1 (Turno 2)
    resp2 = engine.process_question("1", user_id=user_id, synthesize_answer=False)
    assert resp2.needs_clarification is False
    assert "LEFT(" in resp2.sql
    assert "YEAR(" not in resp2.sql
    assert resp2.row_count >= 1
    assert any(row.get("anio") in ("2024", "2025") for row in resp2.rows)


def test_9_pii_violation_error_message_and_anonymized_listing():
    """
    Verifica que:
    1. ASTSQLValidator rechace 'nombres', 'documento', etc., con el mensaje enriquecido
       que orienta a usar 'ha.id AS historia_academica_id' en listados.
    2. Una consulta de listado detallado anonimizado ('lista de egresados de ingenieria de sistemas...')
       genere SQL sin PII proyectando 'ha.id' y recupere filas reales de MariaDB.
    """
    from src.engine.nl2sql_engine import NL2SQLEngine
    from src.engine.sql_validator import ASTSQLValidator

    validator = ASTSQLValidator()
    pii_res = validator.validate("SELECT p.nombres, p.documento FROM persona AS p")
    assert not pii_res.is_valid
    assert pii_res.error_type == "PII_VIOLATION"
    assert "Si la consulta pide una LISTA o DETALLE" in pii_res.error_message
    assert "ha.id AS historia_academica_id" in pii_res.error_message

    # Consulta de listado sin PII
    engine = NL2SQLEngine()
    q = "lista de egresados de ingenieria de sistemas en 2024-2 con papa y numero de matriculas"
    resp = engine.process_question(q, skip_clarification=True, synthesize_answer=False)
    assert resp.row_count >= 1
    assert "nombres" not in resp.sql.lower()
    assert "ha.id" in resp.sql or "historia_academica_id" in resp.sql
    assert any("historia_academica_id" in row for row in resp.rows)


def test_10_query_explainer_non_technical_summary():
    """
    Verifica que QueryExplainer descomponga deterministamente el AST SQL
    en filtros, agrupaciones, conteos y métricas traducidas al español no técnico,
    y que se anexe al final de la síntesis en lenguaje natural.
    """
    from src.engine.query_explainer import QueryExplainer
    from src.engine.db_executor import MariaDBReadOnlyExecutor
    from src.rag.value_prober import DatabaseValueProber

    db = MariaDBReadOnlyExecutor()
    prober = DatabaseValueProber(db_executor=db)
    prober.preload_all_catalogs()
    explainer = QueryExplainer(prober=prober)

    # 1. SQL con filtros de programa, periodo de grado, agrupamiento por estudiante y métricas
    sql = (
        "SELECT ha.id AS historia_academica_id, p.programa AS nombre_programa, ha.papa, "
        "COUNT(DISTINCT m.id) AS numero_matriculas "
        "FROM egreso AS e "
        "JOIN historia_academica AS ha ON e.historia_academica_id = ha.id "
        "JOIN programa AS p ON ha.programa_id = p.id "
        "LEFT JOIN matricula AS m ON ha.id = m.historia_academica_id "
        "WHERE p.id = 'PRE2372' AND e.periodo_grado LIKE '2024-2S%' "
        "GROUP BY ha.id, p.programa, ha.papa "
        "ORDER BY ha.papa DESC "
        "LIMIT 500;"
    )

    info = explainer.explain_to_dict(sql)
    assert any("Ingeniería  De Sistemas" in f or "PRE2372" in f for f in info["filtros"])
    assert any("2024-2S" in f for f in info["filtros"])
    assert any("estudiante individual" in a for a in info["agrupaciones"])
    assert any("matrículas" in m for m in info["metricas"])
    assert any("PAPA" in m for m in info["metricas"])

    text_box = explainer.explain_as_text(sql)
    assert "📌 Parámetros de la consulta aplicada:" in text_box
    assert "• Filtros aplicados:" in text_box
    assert "• Agrupaciones y desglose:" in text_box
    assert "• Conteos y métricas:" in text_box

    # 2. Verificación de síntesis en motor NL2SQL
    engine = NL2SQLEngine(value_prober=prober, db_executor=db)
    rows_mock = [{"historia_academica_id": 1, "nombre_programa": "Ingeniería De Sistemas", "papa": 4.5, "numero_matriculas": 10}]
    ans = engine.synthesize_natural_language_answer(
        question="lista de egresados de ingenieria de sistemas en 2024-2",
        executed_sql=sql,
        rows=rows_mock,
        total_row_count=1,
    )
    assert "📌 Parámetros de la consulta aplicada:" in ans
    assert "Filtros aplicados:" in ans
    assert "Ingeniería  De Sistemas" in ans or "PRE2372" in ans


def test_11_hierarchical_disaggregation_subacceso_paes():
    """
    Verifica que al consultar admitidos de PAES desagregados por modalidad,
    el motor filtre por tsa.tipo_subacceso = 'PAES' y agrupe obligatoriamente por
    sa.subacceso (Nivel 2), devolviendo las distintas modalidades en MariaDB en vez
    de colapsar en una sola fila.
    """
    engine = NL2SQLEngine()
    q = "numero de admitidos de los paes en 2026-1 por cada modalidad"
    res = engine.process_question(q, skip_clarification=True, synthesize_answer=False)

    assert "tipo_subacceso" in res.sql.lower()
    assert "subacceso" in res.sql.lower()
    assert "group by sa.subacceso" in res.sql.lower() or "group by subacceso" in res.sql.lower()
    assert "group by tsa.tipo_subacceso" not in res.sql.lower()
    assert res.row_count >= 2
    assert any("indígenas" in str(r).lower() or "bachilleres" in str(r).lower() for r in res.rows)


def test_12_institutional_context_and_comments_rejection():
    """
    Verifica:
    1. Rechazo estricto de comentarios SQL (-- y /* ... */) con SQL_COMMENTS_NOT_ALLOWED.
    2. Exigencia de contexto institucional obligatorio (s.sede, f.facultad, p.programa) con MISSING_INSTITUTIONAL_CONTEXT.
    3. Expansión ascendente en GraphSchemaLinker (programa -> facultad -> sede).
    4. Ejecución end-to-end sobre 'Música' sin IDs inventados ('PRE242') y con proyección jerárquica.
    """
    from src.engine.sql_validator import ASTSQLValidator
    from src.rag.schema_linker import GraphSchemaLinker

    validator = ASTSQLValidator()

    # 1. Comentarios rechazados
    res_comment = validator.validate("SELECT p.programa FROM programa p WHERE p.id = 'PRE213' /* Reemplaza PRE213 */")
    assert not res_comment.is_valid
    assert res_comment.error_type == "SQL_COMMENTS_NOT_ALLOWED"

    # 2. Contexto institucional faltante
    res_no_ctx = validator.validate("SELECT COUNT(DISTINCT la.id) as total FROM linea_acta la JOIN programa p ON la.programa_id = p.id WHERE p.id = 'PRE242'")
    assert not res_no_ctx.is_valid
    assert res_no_ctx.error_type == "MISSING_INSTITUTIONAL_CONTEXT"

    # 3. Expansión ascendente en GraphSchemaLinker
    linker = GraphSchemaLinker()
    retrieved_prog = linker.retrieve("matriculados en el programa de medicina")
    assert "programa" in retrieved_prog.tables
    assert "facultad" in retrieved_prog.tables
    assert "sede" in retrieved_prog.tables

    retrieved_fac = linker.retrieve("estudiantes por facultad")
    assert "facultad" in retrieved_fac.tables
    assert "sede" in retrieved_fac.tables

    # 4. Ejecución end-to-end
    engine = NL2SQLEngine()
    q = "asignaturas reprobadas en musica en 2026-1"
    res = engine.process_question(q, skip_clarification=True, synthesize_answer=False)

    assert "pre242" in res.sql.lower()
    assert "pre213" not in res.sql.lower()
    assert "/*" not in res.sql
    assert "--" not in res.sql
    assert "sede" in res.sql.lower()
    assert "facultad" in res.sql.lower()
    assert "programa" in res.sql.lower()
    assert res.row_count >= 1
    assert any("artes" in str(r).lower() or "bogotá" in str(r).lower() for r in res.rows)


def test_13_auto_repair_institutional_context():
    """
    Verifica que:
    1. ASTSQLValidator.repair_institutional_context repare determinísticamente consultas
       que filtran por programa/facultad/sede pero carecen de la proyección jerárquica y JOINs institucionales.
    2. Las consultas como 'numero de admitidos en ingenieria de sistemas en 2024-1' o
       'promedio de papa en derecho' se resuelvan exitosamente en el Intento #1
       sin agotar los 3 intentos de autocorrección por MISSING_INSTITUTIONAL_CONTEXT.
    """
    from src.engine.nl2sql_engine import NL2SQLEngine
    from src.engine.sql_validator import ASTSQLValidator

    validator = ASTSQLValidator()

    # 1. Verificación directa de autorreparación del AST
    raw_sql = (
        "SELECT COUNT(DISTINCT a.id) AS total_admitidos "
        "FROM admision AS a "
        "JOIN historia_academica AS ha ON a.historia_academica_id = ha.id "
        "JOIN programa AS p ON ha.programa_id = p.id "
        "WHERE p.id = 'PRE2372' AND a.convocatoria LIKE '2024-1%'"
    )
    val_initial = validator.validate(raw_sql)
    assert not val_initial.is_valid
    assert val_initial.error_type == "MISSING_INSTITUTIONAL_CONTEXT"

    repaired = validator.repair_institutional_context(raw_sql)
    assert repaired is not None
    assert "facultad" in repaired.lower()
    assert "sede" in repaired.lower()
    assert "nombre_sede" in repaired.lower()
    assert "nombre_facultad" in repaired.lower()
    assert "nombre_programa" in repaired.lower()
    assert "group by" in repaired.lower()

    val_repaired = validator.validate(repaired)
    assert val_repaired.is_valid
    assert val_repaired.error_type == "NONE"

    # 2. Ejecución End-to-End en el motor NL2SQL
    engine = NL2SQLEngine()
    q = "numero de admitidos en ingenieria de sistemas en 2024-1"
    res = engine.process_question(q, skip_clarification=True, synthesize_answer=False)
    assert len(res.attempts) == 1
    assert res.attempts[0].status == "SUCCESS"
    assert res.row_count >= 1
    assert "nombre_sede" in res.sql
    assert "nombre_facultad" in res.sql
    assert "nombre_programa" in res.sql
    assert any("bogotá" in str(r).lower() or "sistemas" in str(r).lower() for r in res.rows)










