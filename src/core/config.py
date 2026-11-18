"""
Configuración centralizada del prototipo Text-to-SQL (DNPPr - UNAL).
Utiliza Pydantic Settings v2 para cargar y validar variables desde `.env`.
"""

from pathlib import Path
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Configuración tipada del sistema cargada desde el archivo `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- MariaDB (Ejecución Relacional en Solo Lectura) ---
    MARIADB_HOST: str = Field(default="127.0.0.1", description="Host del servidor MariaDB")
    MARIADB_PORT: int = Field(default=3307, description="Puerto mapeado de MariaDB")
    MARIADB_DATABASE: str = Field(
        default="evaluacion_institucional_unal",
        description="Nombre de la base de datos institucional",
    )
    MARIADB_READONLY_USER: str = Field(
        default="dnppr_readonly",
        description="Usuario con privilegios exclusivos SELECT (Defense-in-Depth)",
    )
    MARIADB_READONLY_PASSWORD: str = Field(
        default="dnppr_readonly_2026",
        description="Contraseña del usuario de solo lectura",
    )

    # --- ChromaDB (Almacén Vectorial de Esquema) ---
    CHROMA_HOST: str = Field(default="localhost", description="Host del contenedor ChromaDB")
    CHROMA_PORT: int = Field(default=8001, description="Puerto expuesto de ChromaDB")
    CHROMA_COLLECTION_NAME: str = Field(
        default="dnppr_schema_metadata",
        description="Nombre de la colección vectorial de metadatos DDL",
    )

    # --- Ollama (Inferencia y Embeddings Locales - Soberanía de Datos RNF-01) ---
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="URL base del servidor local de Ollama",
    )
    EMBEDDING_MODEL: str = Field(
        default="bge-m3",
        description="Modelo de embeddings densos multilingüe (1024 dimensiones)",
    )
    EMBEDDING_DIMENSION: int = Field(
        default=1024,
        description="Dimensión esperada de los vectores producidos por BGE-M3",
    )
    SLM_SQL_MODEL: str = Field(
        default="qwen2.5-coder:7b",
        description="SLM local especializado en traducción Text-to-SQL",
    )
    SLM_NUM_CTX: int = Field(
        default=16384,
        description="Tamaño de ventana de contexto en tokens para inferencia en Ollama",
    )
    SLM_SYNTHESIS_MODEL: str = Field(
        default="llama3.2:3b",
        description="SLM local para síntesis de respuesta en prosa administrativa",
    )

    # --- Rutas de Datos ---
    METADATA_SCHEMA_PATH: Path = Field(
        default=PROJECT_ROOT / "data" / "metadata_schema.json",
        description="Ruta al catálogo maestro de metadatos relacionales",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retorna una instancia singleton en caché de la configuración del sistema."""
    return Settings()


settings = get_settings()
