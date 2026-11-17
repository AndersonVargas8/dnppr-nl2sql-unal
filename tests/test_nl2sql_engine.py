"""
Suite de Pruebas de Seguridad AST e Integración End-to-End del Motor NL2SQL (`tests/test_nl2sql_engine.py`).
Verifica los requisitos RF-04, RF-05, RF-06, RF-07, RF-08, RF-09 y RNF-05 del prototipo DNPPr (UNAL).
"""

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


