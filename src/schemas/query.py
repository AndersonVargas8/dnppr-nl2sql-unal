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
    role: str = Field(
        default="auditor",
        description="Rol del usuario solicitante: 'auditor' (retorna pipeline_trace completo) o 'directivo' (oculta pipeline_trace).",
    )
    skip_clarification: bool = Field(
        default=False,
        description="Si es True, omite la pausa de desambiguación interactiva y selecciona automáticamente la mejor coincidencia de catálogo.",
    )
    context_memory: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Memoria contextual de desambiguación: selected_code, entity_id, entity_type, is_none_of_above, previous_question.",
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
    tables: List[str] = Field(
        default_factory=list,
        description="Tablas validadas presentes en la sentencia SQL.",
    )
    columns: List[str] = Field(
        default_factory=list,
        description="Columnas validadas presentes en la sentencia SQL.",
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


class ClarificationOption(BaseModel):
    """Opción sugerida para desambiguar interactivamente una consulta académica."""

    label: str = Field(..., description="Texto descriptivo de la opción (ej. 'Pregrado - Sede Bogotá')")
    code: Optional[str] = Field(default=None, description="Código identificador de la entidad (ej. 'PRE211', '201', 'PAES')")
    entity_id: Optional[str] = Field(default=None, description="ID o clave primaria en la base de datos (ej. 'PRE211')")
    entity_type: Optional[str] = Field(default=None, description="Tipo de entidad académica (programa, facultad, sede, subacceso, none)")
    entity_name: Optional[str] = Field(default=None, description="Nombre oficial de la entidad en la base de datos")
    level: Optional[str] = Field(default=None, description="Nivel curricular asociado (ej. Pregrado, Maestría)")
    sede: Optional[str] = Field(default=None, description="Sede universitaria")
    is_none_of_above: bool = Field(default=False, description="True si representa la opción 'Ninguna de las anteriores'")
    rephrased_question: str = Field(..., description="Pregunta precisa y desambiguada lista para ejecutar")


class ClarificationPayload(BaseModel):
    """Estructura de opciones cuando el sistema detecta ambigüedad en la consulta."""

    message: str = Field(..., description="Explicación institucional de la ambigüedad detectada.")
    entity_type: Optional[str] = Field(default="programa", description="Tipo principal de entidad en ambigüedad")
    original_question: Optional[str] = Field(default=None, description="Pregunta original que generó la ambigüedad")
    options: List[ClarificationOption] = Field(
        default_factory=list,
        description="Opciones de desambiguación disponibles.",
    )


class PipelineTrace(BaseModel):
    """Telemetría exhaustiva de observabilidad para el Rol Auditor Técnico / Analista."""

    normalized_question: str = Field(
        ...,
        description="Pregunta tras aplicar normalización canónica de periodos YYYY-1S/YYYY-2S y limpieza.",
    )
    vector_candidates: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Tablas semilla recuperadas por ChromaDB (BGE-M3) con puntajes de similitud coseno.",
    )
    bridge_tables: List[str] = Field(
        default_factory=list,
        description="Tablas intermedias inyectadas por NetworkX para garantizar conexidad topológica.",
    )
    schema_reduction_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Porcentaje de reducción respecto a las 25 tablas del catálogo institucional.",
    )
    value_probing_matches: List[str] = Field(
        default_factory=list,
        description="Coincidencias difusas encontradas en catálogos por DatabaseValueProber.",
    )
    ast_validation: Dict[str, Any] = Field(
        default_factory=dict,
        description="Detalle de la auditoría de seguridad SQLGlot (nodo raíz, tablas, columnas, anti-PII, límite).",
    )
    timings_ms: Dict[str, float] = Field(
        default_factory=dict,
        description="Desglose real de tiempos de ejecución por fase del pipeline en milisegundos.",
    )
    schema_edges: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Aristas relacionales (FK) entre las tablas vinculadas para renderizar el diagrama de esquema.",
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
    query_criteria: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Desglose determinista de filtros, agrupaciones y métricas para usuarios no técnicos.",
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
    role: str = Field(
        default="auditor",
        description="Rol bajo el cual se generó la respuesta ('auditor' o 'directivo').",
    )
    pipeline_trace: Optional[PipelineTrace] = Field(
        default=None,
        description="Telemetría detallada del pipeline visible únicamente para Rol Auditor.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True si la pregunta presentó ambigüedades de nivel o sede que requieren selección.",
    )
    clarification: Optional[ClarificationPayload] = Field(
        default=None,
        description="Opciones de desambiguación si needs_clarification es True.",
    )
