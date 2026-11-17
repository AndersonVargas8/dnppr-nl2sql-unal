"""
Contratos Pydantic v2 para las solicitudes de consulta en lenguaje natural,
validación estática AST (SQLGlot), trazabilidad de intentos de autocorrección
y respuesta estructurada del motor NL2SQL (DNPPr - UNAL).
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Contrato de entrada para una consulta en lenguaje natural."""

    question: str = Field(
        ...,
        min_length=3,
        description="Pregunta formulada en lenguaje natural por el usuario administrativo.",
    )
    synthesize_answer: bool = Field(
        default=True,
        description="Indica si se debe generar una síntesis ejecutiva en prosa con Llama-3.2:3B.",
    )
    user_id: Optional[str] = Field(
        default="dnppr_analyst",
        description="Identificador institucional opcional del solicitante para auditoría.",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Número máximo de intentos en el bucle de autocorrección.",
    )


class ValidationResult(BaseModel):
    """Contrato de salida del interceptor de seguridad estático AST (SQLGlot)."""

    is_valid: bool = Field(
        ...,
        description="True si la sentencia cumple la política de solo lectura, catálogo y privacidad.",
    )
    sanitized_sql: Optional[str] = Field(
        default=None,
        description="Sentencia SQL limpia y transpilada al dialecto MariaDB/MySQL con protección LIMIT.",
    )
    error_type: Optional[str] = Field(
        default=None,
        description="Categoría del error detectado (NONE, MUTATION_DETECTED, SYNTAX_ERROR, SCHEMA_MISMATCH, PII_VIOLATION).",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Mensaje diagnóstico detallado para realimentar el bucle de autocorrección.",
    )
    root_node: Optional[str] = Field(
        default=None,
        description="Nombre del nodo raíz del AST analizado (ej. Select, Union).",
    )


class AttemptTrace(BaseModel):
    """Trazabilidad individual de cada intento dentro del bucle de traducción y autocorrección."""

    attempt: int = Field(..., ge=1, description="Número de intento (1..N)")
    generated_sql: str = Field(..., description="Sentencia SQL generada o sanitizada en este intento")
    status: str = Field(
        ...,
        description="Estado del intento (SUCCESS, AST_REJECTED, DB_ERROR)",
    )
    error_detail: Optional[str] = Field(
        default=None,
        description="Detalle del error sintáctico, de catálogo o de ejecución en MariaDB si falló.",
    )


class QueryResponse(BaseModel):
    """Contrato de respuesta final entregado tras ejecutar el pipeline NL2SQL."""

    question: str = Field(..., description="Pregunta original en lenguaje natural.")
    sql: str = Field(..., description="Sentencia SQL final validada y ejecutada en MariaDB.")
    columns: List[str] = Field(
        default_factory=list,
        description="Nombres de las columnas devueltas por la consulta SQL.",
    )
    rows: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Tuplas de datos recuperadas desde MariaDB serializadas como diccionarios.",
    )
    row_count: int = Field(..., ge=0, description="Total de filas retornadas por la consulta.")
    natural_language_answer: Optional[str] = Field(
        default=None,
        description="Respuesta ejecutiva en prosa administrativa sintetizada a partir de los datos.",
    )
    retrieved_tables: List[str] = Field(
        default_factory=list,
        description="Subconjunto de tablas del esquema vinculadas por GraphSchemaLinker.",
    )
    attempts: List[AttemptTrace] = Field(
        default_factory=list,
        description="Historial de intentos realizados por el bucle de traducción y autocorrección.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Latencia total de procesamiento de extremo a extremo en milisegundos.",
    )
