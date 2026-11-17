#!/usr/bin/env python3
"""
Pipeline de Serialización e Ingesta Vectorial de Metadatos (`scripts/ingest_metadata.py`).
Lee y valida `data/metadata_schema.json` mediante `SchemaCatalog`, construye documentos
textuales semánticamente ricos para las 25 tablas del catálogo, genera incrustaciones
densas de 1024 dimensiones con `bge-m3` vía Ollama y las indexa en ChromaDB (`dnppr-chromadb`).
"""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from src.core.config import settings
from src.rag.embeddings import OllamaEmbeddingFunction
from src.rag.schema_linker import build_table_document
from src.schemas.metadata import SchemaCatalog


def ingest_schema_metadata() -> dict:
    """
    Ejecuta el pipeline completo de validación, serialización textual e indexación
    vectorial de las 25 tablas en ChromaDB.
    """
    t_start = time.perf_counter()

    print("=" * 78)
    print("PIPELINE DE INGESTA VECTORIAL DE METADATOS - DNPPr (UNAL)")
    print("=" * 78)

    # 1. Lectura y validación con Pydantic v2
    print(f"[1/4] Validando catálogo desde: {settings.METADATA_SCHEMA_PATH}")
    catalog = SchemaCatalog.from_json_file(settings.METADATA_SCHEMA_PATH)
    num_tables = len(catalog.tables)
    total_cols = sum(len(t.columns) for t in catalog.tables)
    total_fks = sum(len(t.foreign_keys) for t in catalog.tables)
    print(
        f"      Catálogo válido: {num_tables} tablas | {total_cols} columnas | {total_fks} llaves foráneas."
    )

    # 2. Construcción de documentos enriquecidos y metadatos JSON serializados
    print("[2/4] Construyendo documentos semánticos enriquecidos por tabla...")
    ids = []
    documents = []
    metadatas = []

    for table in catalog.tables:
        doc_text = build_table_document(table, max_categorical_values=40)
        ids.append(table.table_name)
        documents.append(doc_text)
        metadatas.append(
            {
                "table_name": table.table_name,
                "num_columns": len(table.columns),
                "num_foreign_keys": len(table.foreign_keys),
                "primary_key": ",".join(table.primary_key),
                "table_json": json.dumps(table.model_dump(), ensure_ascii=False),
            }
        )

    # 3. Generación de embeddings locales con Ollama (bge-m3)
    print(
        f"[3/4] Generando vectores densos con Ollama ({settings.EMBEDDING_MODEL} @ {settings.OLLAMA_BASE_URL})..."
    )
    embedding_fn = OllamaEmbeddingFunction(
        base_url=settings.OLLAMA_BASE_URL,
        model_name=settings.EMBEDDING_MODEL,
        expected_dim=settings.EMBEDDING_DIMENSION,
    )
    embeddings = embedding_fn(documents)
    vector_dim = len(embeddings[0]) if embeddings else 0

    # 4. Conexión a ChromaDB y recreación limpia de la colección con espacio coseno
    print(
        f"[4/4] Indexando en ChromaDB ({settings.CHROMA_HOST}:{settings.CHROMA_PORT}) "
        f"-> colección '{settings.CHROMA_COLLECTION_NAME}' (hnsw:space=cosine)..."
    )
    client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)

    existing_names = [
        c.name if hasattr(c, "name") else str(c) for c in client.list_collections()
    ]
    if settings.CHROMA_COLLECTION_NAME in existing_names:
        client.delete_collection(name=settings.CHROMA_COLLECTION_NAME)

    collection = client.create_collection(
        name=settings.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_fn,
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    indexed_count = collection.count()
    elapsed_sec = time.perf_counter() - t_start

    print("-" * 78)
    print("MÉTRICAS DE EJECUCIÓN DE INGESTA:")
    print(f"  * Colección ChromaDB    : {settings.CHROMA_COLLECTION_NAME}")
    print(f"  * Métrica de similitud  : cosine (L2-normalized vectors)")
    print(f"  * Modelo de Embeddings  : {settings.EMBEDDING_MODEL}")
    print(f"  * Total tablas indexadas: {indexed_count} / {num_tables}")
    print(f"  * Dimensión del vector  : {vector_dim}")
    print(f"  * Latencia total ingesta: {elapsed_sec:.3f} segundos ({elapsed_sec / num_tables:.3f} s/tabla)")
    print("=" * 78)

    return {
        "indexed_count": indexed_count,
        "vector_dim": vector_dim,
        "elapsed_sec": elapsed_sec,
    }


if __name__ == "__main__":
    ingest_schema_metadata()
