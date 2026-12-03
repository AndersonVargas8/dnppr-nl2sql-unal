# Sistema de Consulta Académica NL2SQL — DNPPr (UNAL)

Prototipo de traducción de consultas en lenguaje natural a SQL (**NL2SQL**) con ejecución local soberana para la **Dirección Nacional de Programas Curriculares de Pregrado (DNPPr)** de la **Universidad Nacional de Colombia**.

---

## Arquitectura del Pipeline

1. **Vinculación de esquema en grafo (`GraphSchemaLinker`):** recuperación semántica de tablas mediante **ChromaDB** + embeddings **BGE-M3** (ejecución en CPU) y reparación topológica de conectividad con **NetworkX** sobre el catálogo relacional ([`data/metadata_schema.json`](data/metadata_schema.json)).
2. **Sondeo activo de catálogos (`DatabaseValueProber`):** coincidencia difusa (*fuzzy matching*) contra catálogos oficiales en MariaDB y desambiguación interactiva (*Human-in-the-Loop*) cuando existen múltiples entidades candidatas.
3. **Generación SQL determinista y autocorrección (`NL2SQLEngine`):** traducción con **Qwen2.5-Coder:7B** (`temperature=0.0`, `num_ctx=8192`) y bucle de autocorrección de hasta 3 intentos realimentado con errores AST o de base de datos.
4. **Validación estática AST (`ASTSQLValidator`):** análisis sintáctico y de seguridad con **SQLGlot** (solo lectura, verificación de catálogo, protección anti-PII y límite de filas).
5. **Ejecución segura (`MariaDBReadOnlyExecutor`):** ejecución en **MariaDB 10.11** bajo el usuario restringido `dnppr_readonly`.
6. **Síntesis ejecutiva (`Llama-3.2:3B` + `QueryExplainer`):** generación de resumen en prosa institucional acompañado del desglose determinista de filtros, agrupaciones y métricas.

---

## Estructura del Repositorio

```text
.
├── data/                   # Esquema esqueleto (metadata_schema.example.json) y benchmark
├── database/init/          # Esqueletos DDL/semillas (*.example.sql); los .sql reales van en repo privado
├── docs/                   # Documentación arquitectónica, diagramas y guía del benchmark
├── scripts/                # Ingesta vectorial (ingest_metadata.py), carga y evaluación de benchmark
├── src/
│   ├── api/                # Servidor FastAPI (main.py) e interfaz web (static/index.html)
│   ├── core/               # Configuración tipada Pydantic Settings (config.py)
│   ├── engine/             # Motor NL2SQL, validador AST, ejecutor MariaDB y explicador SQL
│   ├── rag/                # Embeddings BGE-M3, Schema-Linker en grafos y Value Prober
│   └── schemas/            # Contratos Pydantic v2 de entrada, salida y trazabilidad
├── tests/                  # Pruebas unitarias y de integración
├── docker-compose.yml      # Contenedores MariaDB 10.11 y ChromaDB
├── .env.example            # Plantilla de variables de entorno
└── requirements.txt        # Dependencias Python
```

---

## Requisitos Previos

- **Python 3.12+**
- **Docker** y **Docker Compose**
- **Ollama** instalado localmente con los siguientes modelos descargados:
  ```bash
  ollama pull qwen2.5-coder:7b
  ollama pull llama3.2:3b
  ollama pull bge-m3
  ```

---

## Instalación y Puesta en Marcha

1. **Obtener el esquema SQL y metadatos desde el repositorio privado:**
   Los archivos completos de esquema relacional y catálogos (`database/init/01_schema.sql`, `database/init/02_seed_catalogs.sql` y `data/metadata_schema.json`) no se incluyen en este repositorio público por motivos de confidencialidad institucional; se encuentran alojados en el repositorio privado:
   - `https://github.com/andersonvargas8/dnppr-nl2sql-schema-private`
   - En este repositorio se incluyen únicamente archivos esqueleto de referencia (`database/init/01_schema.example.sql`, `database/init/02_seed_catalogs.example.sql` y `data/metadata_schema.example.json`).
   - Solicita acceso al repositorio privado y copia los archivos reales a sus rutas locales (`database/init/*.sql` y `data/metadata_schema.json`), los cuales están ignorados en `.gitignore`.

2. **Configurar variables de entorno:**
   ```bash
   cp .env.example .env
   ```

3. **Levantar MariaDB y ChromaDB:**
   ```bash
   docker compose up -d
   ```

4. **Instalar dependencias Python:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

5. **Indexar metadatos del esquema en ChromaDB:**
   ```bash
   python scripts/ingest_metadata.py
   ```

6. **Iniciar la API y la interfaz web:**
   ```bash
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
   ```
   Abrir en el navegador: **http://localhost:8000**

---

## Optimización para GPUs de 8 GB VRAM (ej. AMD RX 6600)

- `bge-m3` está configurado para ejecutarse explícitamente en **CPU** (`options: {"num_gpu": 0}`) en [`src/rag/embeddings.py`](src/rag/embeddings.py).
- `qwen2.5-coder:7b` usa `SLM_NUM_CTX=8192` y `llama3.2:3b` usa `num_ctx=4096`, ambos con `keep_alive=-1`.
- Si Ollama corre como servicio `systemd`, se recomienda configurar concurrencia en `sudo systemctl edit ollama`:
  ```ini
  [Service]
  Environment="OLLAMA_MAX_LOADED_MODELS=2"
  Environment="OLLAMA_KEEP_ALIVE=-1"
  ```

---

## Endpoints Principales

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Interfaz web institucional (etapas en vivo, diagrama de esquema e historial de sesión) |
| `GET` | `/api/v1/health` | Estado de conectividad con MariaDB, ChromaDB y Ollama |
| `POST` | `/api/v1/query` | Ejecución síncrona del pipeline NL2SQL |
| `POST` | `/api/v1/query/stream` | Ejecución en streaming NDJSON con eventos de etapa y tiempos por fase |

---

## Pruebas y Benchmark

- **Pruebas automatizadas:**
  ```bash
  pytest
  ```
- **Evaluación del benchmark institucional:** consultar [`docs/benchmark.md`](docs/benchmark.md) y ejecutar:
  ```bash
  python scripts/evaluate_benchmark.py
  ```
