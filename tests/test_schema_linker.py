"""
Pruebas Unitarias y de Integración para el Módulo de Ingesta de Metadatos y Schema-Linking.
Verifica el cumplimiento de los requisitos RF-02 y RF-03 del prototipo Text-to-SQL (DNPPr - UNAL).
"""

import json
import chromadb
import networkx as nx
import numpy as np
import pytest

from src.core.config import settings
from src.rag.schema_linker import GraphSchemaLinker
from src.schemas.metadata import SchemaCatalog


def test_1_validate_metadata_schema_catalog() -> None:
    """
    Prueba 1: Verifica la validación estructural y referencial exitosa de las 25 tablas
    de `data/metadata_schema.json` mediante `SchemaCatalog` (Pydantic v2).
    """
    catalog = SchemaCatalog.from_json_file(settings.METADATA_SCHEMA_PATH)
    assert len(catalog.tables) == 25, f"Se esperaban 25 tablas, se encontraron {len(catalog.tables)}"

    table_names = {t.table_name for t in catalog.tables}
    expected_core_tables = {
        "historia_academica",
        "subacceso",
        "sede",
        "programa",
        "facultad",
        "asignatura",
        "uab",
        "tipo_acceso",
    }
    assert expected_core_tables.issubset(table_names)

    # Verificar que asignatura.cod_uab -> uab.cod_uab fue validada como UNIQUE KEY
    asignatura = catalog.get_table("asignatura")
    assert asignatura is not None
    fk_uab = [fk for fk in asignatura.foreign_keys if fk.ref_table == "uab"]
    assert len(fk_uab) == 1
    assert fk_uab[0].ref_column == "cod_uab"


def test_2_chromadb_collection_has_25_vectors_1024d() -> None:
    """
    Prueba 2: Verifica la existencia de los 25 vectores en ChromaDB (`dnppr_schema_metadata`),
    su dimensionalidad (1024 dimensiones de BGE-M3), su normalización L2 y el JSON en metadatos.
    """
    client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
    collection = client.get_collection(name=settings.CHROMA_COLLECTION_NAME)

    count = collection.count()
    assert count == 25, f"Se esperaban 25 vectores en ChromaDB, existen {count}"

    result = collection.get(
        ids=["historia_academica", "subacceso"],
        include=["embeddings", "metadatas", "documents"],
    )
    embeddings = result.get("embeddings")
    metadatas = result.get("metadatas")

    assert embeddings is not None and len(embeddings) == 2
    for emb in embeddings:
        assert len(emb) == 1024, f"Dimensión esperada 1024, recibida {len(emb)}"
        norm = float(np.linalg.norm(emb))
        assert pytest.approx(norm, rel=1e-3) == 1.0, f"El vector no está normalizado L2 (norma={norm})"

    assert metadatas is not None and len(metadatas) == 2
    for meta in metadatas:
        assert "table_json" in meta
        parsed = json.loads(str(meta["table_json"]))
        assert "table_name" in parsed and "columns" in parsed


def test_3_graph_schema_linker_peama_orinoquia_query() -> None:
    """
    Prueba 3: Verifica que ante la consulta:
    '¿Cuál es el promedio del PAPA de los estudiantes activos del programa PEAMA Orinoquía por facultad?'
    el `GraphSchemaLinker` recupere `historia_academica`, `subacceso`, `sede`, `programa` y `facultad`,
    garantizando un subgrafo 100% conexo y reduciendo el contexto de 25 tablas a menos de 8 tablas.
    """
    linker = GraphSchemaLinker()
    query = (
        "¿Cuál es el promedio del PAPA de los estudiantes activos "
        "del programa PEAMA Orinoquía por facultad?"
    )

    retrieved = linker.link_schema(query=query, top_k=5)
    retrieved_set = set(retrieved.tables)

    required_tables = {"historia_academica", "subacceso", "sede", "programa", "facultad"}
    missing = required_tables - retrieved_set
    assert not missing, (
        f"Faltan tablas requeridas en el subesquema recuperado: {missing}. "
        f"Recuperadas: {retrieved.tables}"
    )

    # Verificar reducción de contexto (< 8 tablas de un total de 25 -> reducción > 68%)
    assert len(retrieved.tables) < 8, (
        f"El subgrafo debe tener menos de 8 tablas, obtuvo {len(retrieved.tables)}: {retrieved.tables}"
    )

    # Verificar que el subgrafo sea 100% conexo en NetworkX
    subg = linker.graph.subgraph(retrieved.tables)
    assert nx.is_connected(subg), (
        f"El subgrafo recuperado no es conexo: componentes = {list(nx.connected_components(subg))}"
    )

    # Verificar serialización DDL y rutas de JOIN recomendadas
    assert "CREATE TABLE `historia_academica`" in retrieved.ddl_context
    assert "CREATE TABLE `facultad`" in retrieved.ddl_context
    assert "-- RUTAS DE JOIN RECOMENDADAS:" in retrieved.ddl_context
    assert len(retrieved.business_rules) > 0

    total_catalog_tables = len(linker.catalog.tables)
    reduction_pct = (1.0 - (len(retrieved.tables) / total_catalog_tables)) * 100.0
    print("\n" + "=" * 72)
    print("RESULTADO DE SCHEMA-LINKING Y REPARACIÓN EN GRAFO (Prueba 3):")
    print(f"  * Consulta LN            : {query}")
    print(f"  * Candidatos Top-K (Seed): {retrieved.seed_tables}")
    print(f"  * Puntajes Coseno Top-K  : {retrieved.similarity_scores}")
    print(f"  * Tablas Puente (NetworkX): {retrieved.bridge_tables}")
    print(f"  * Subgrafo Final (S_sub) : {retrieved.tables}")
    print(
        f"  * Reducción de Esquema   : {total_catalog_tables} -> {len(retrieved.tables)} tablas "
        f"({reduction_pct:.1f}% de reducción)"
    )
    print(f"  * Reglas de Negocio      : {len(retrieved.business_rules)} inyectadas")
    print("=" * 72)
