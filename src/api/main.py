"""
Servicio Coordinador RESTful en FastAPI (`src/api/main.py`).
Implementa la capa de orquestación y presentación descrita en la Sección 1.2.2 y 1.3.1
del diseño arquitectónico del prototipo de la DNPPr (Universidad Nacional de Colombia).
"""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Dict

import chromadb
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from src.core.config import settings
from src.engine.db_executor import MariaDBReadOnlyExecutor
from src.engine.nl2sql_engine import NL2SQLEngine
from src.schemas.query import QueryRequest, QueryResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="DNPPr Text-to-SQL API - Universidad Nacional de Colombia",
    description=(
        "API de traducción de consultas en lenguaje natural a SQL sobre MariaDB "
        "con Schema-Linking en grafos (ChromaDB + BGE-M3 + NetworkX), "
        "validación estática AST (SQLGlot) e inferencia local (Qwen2.5-Coder:7B / Llama-3.2:3B)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine_instance: NL2SQLEngine | None = None


def get_engine() -> NL2SQLEngine:
    """Inicialización perezosa singleton del motor NL2SQLEngine."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = NL2SQLEngine()
    return _engine_instance


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Sirve la interfaz web ligera autocontenida de la DNPPr."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Archivo index.html no encontrado.")
    return FileResponse(index_file)


@app.get("/api/v1/health")
def health_check() -> Dict[str, Any]:
    """
    Verifica la conectividad en vivo con los 3 subsistemas locales:
    1. MariaDB (`SELECT 1` bajo `dnppr_readonly`)
    2. ChromaDB (`heartbeat()` y conteo de vectores en `dnppr_schema_metadata`)
    3. Servidor local de Ollama (`GET /api/tags`)
    """
    components: Dict[str, Any] = {
        "mariadb": {"status": "down"},
        "chromadb": {"status": "down"},
        "ollama": {"status": "down"},
    }

    # 1. MariaDB check
    try:
        executor = MariaDBReadOnlyExecutor()
        _, rows = executor.execute_query("SELECT 1 AS ok;")
        if rows and rows[0].get("ok") == 1:
            components["mariadb"] = {
                "status": "up",
                "host": f"{settings.MARIADB_HOST}:{settings.MARIADB_PORT}",
                "database": settings.MARIADB_DATABASE,
                "user": settings.MARIADB_READONLY_USER,
            }
    except Exception as exc:
        components["mariadb"] = {"status": "down", "error": str(exc)}

    # 2. ChromaDB check
    try:
        client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
        hb = client.heartbeat()
        col = client.get_collection(name=settings.CHROMA_COLLECTION_NAME)
        components["chromadb"] = {
            "status": "up",
            "heartbeat": hb,
            "collection": settings.CHROMA_COLLECTION_NAME,
            "indexed_tables": col.count(),
        }
    except Exception as exc:
        components["chromadb"] = {"status": "down", "error": str(exc)}

    # 3. Ollama check
    try:
        resp = requests.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m.get("name") for m in resp.json().get("models", [])]
        components["ollama"] = {
            "status": "up",
            "base_url": settings.OLLAMA_BASE_URL,
            "models": models,
        }
    except Exception as exc:
        components["ollama"] = {"status": "down", "error": str(exc)}

    all_up = all(c.get("status") == "up" for c in components.values())
    return {
        "status": "healthy" if all_up else "degraded",
        "service": "DNPPr Text-to-SQL API - Universidad Nacional de Colombia",
        "components": components,
    }


@app.post("/api/v1/query", response_model=QueryResponse)
def execute_nl2sql_query(request: QueryRequest) -> QueryResponse:
    """
    Endpoint principal de traducción y ejecución segura Text-to-SQL.
    """
    try:
        engine = get_engine()
        return engine.run(request)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/query/stream")
async def stream_nl2sql_query(request: QueryRequest) -> StreamingResponse:
    """
    Endpoint en streaming (NDJSON) que emite cada etapa real del pipeline en tiempo real,
    incluyendo los reintentos del bucle de autocorrección y su duración en milisegundos.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue()

    def _push(event: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def _worker() -> None:
        try:
            engine = get_engine()
            response = engine.run(request, progress_callback=_push)
            _push({"type": "result", "data": response.model_dump()})
        except Exception as exc:
            _push({"type": "error", "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_stream() -> AsyncIterator[str]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(
        _event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
