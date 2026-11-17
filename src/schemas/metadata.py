"""
Modelos y contratos Pydantic v2 para el catálogo de metadatos DDL (`data/metadata_schema.json`)
y la salida del módulo de Schema-Linking (`RetrievedSchema`, sección 1.3.1 del diseño).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, Field, model_validator


class ColumnMetadata(BaseModel):
    """Metadatos técnicos y semánticos de una columna física en MariaDB."""

    name: str = Field(..., min_length=1, description="Nombre exacto de la columna en MariaDB")
    type: str = Field(..., min_length=1, description="Tipo de dato SQL exacto (ej. INT(11), VARCHAR(255))")
    nullable: bool = Field(default=True, description="Indica si la columna admite valores NULL")
    constraints: List[str] = Field(
        default_factory=list,
        description="Restricciones de la columna (PRIMARY KEY, NOT NULL, AUTO_INCREMENT, UNIQUE, FOREIGN KEY)",
    )
    description: str = Field(..., min_length=1, description="Descripción funcional y analítica de la columna")
    semantic_aliases: List[str] = Field(
        default_factory=list,
        description="Sinónimos administrativos y términos de dominio en la DNPPr",
    )
    categorical_values: List[str] = Field(
        default_factory=list,
        description="Valores categóricos literales representativos almacenados en la columna",
    )


class ForeignKeyMetadata(BaseModel):
    """Definición de una relación de llave foránea saliente desde una tabla."""

    column: str = Field(..., min_length=1, description="Nombre de la columna llave foránea local")
    ref_table: str = Field(..., min_length=1, description="Nombre de la tabla referenciada")
    ref_column: str = Field(..., min_length=1, description="Nombre de la columna referenciada (PK o UNIQUE)")


class TableMetadata(BaseModel):
    """Metadatos completos de una tabla física del esquema `evaluacion_institucional_unal`."""

    table_name: str = Field(..., min_length=1, description="Nombre exacto de la tabla en MariaDB")
    table_description: str = Field(
        ...,
        min_length=1,
        description="Descripción funcional de la entidad dentro del dominio de la DNPPr",
    )
    primary_key: List[str] = Field(
        ...,
        min_length=1,
        description="Lista de columnas que conforman la llave primaria de la tabla",
    )
    foreign_keys: List[ForeignKeyMetadata] = Field(
        default_factory=list,
        description="Lista de llaves foráneas salientes hacia otras tablas del catálogo",
    )
    business_rules: List[str] = Field(
        default_factory=list,
        description="Reglas de negocio institucionales aplicables a la tabla en el dominio DNPPr",
    )
    columns: List[ColumnMetadata] = Field(
        ...,
        min_length=1,
        description="Lista detallada de columnas de la tabla",
    )

    @model_validator(mode="after")
    def validate_internal_consistency(self) -> "TableMetadata":
        """Verifica que las llaves primarias y foráneas locales existan en `columns`."""
        col_names: Set[str] = {c.name for c in self.columns}
        for pk in self.primary_key:
            if pk not in col_names:
                raise ValueError(
                    f"Tabla '{self.table_name}': la columna PK '{pk}' no existe en la lista de columnas."
                )
        for fk in self.foreign_keys:
            if fk.column not in col_names:
                raise ValueError(
                    f"Tabla '{self.table_name}': la columna FK local '{fk.column}' no existe en la lista de columnas."
                )
        return self


class SchemaCatalog(BaseModel):
    """
    Catálogo raíz que agrupa y valida referencialmente las 25 tablas de `data/metadata_schema.json`.
    Garantiza integridad de grafo antes de indexar en ChromaDB o construir el grafo en NetworkX.
    """

    tables: List[TableMetadata] = Field(..., min_length=1, description="Lista de tablas del esquema")

    @model_validator(mode="after")
    def validate_referential_integrity(self) -> "SchemaCatalog":
        """
        Verifica que toda clave foránea (`ref_table`, `ref_column`) exista en el catálogo
        y apunte a una columna que sea `primary_key` o posea la restricción `"UNIQUE"`.
        """
        table_map: Dict[str, TableMetadata] = {}
        for t in self.tables:
            if t.table_name in table_map:
                raise ValueError(f"Tabla duplicada en el catálogo: '{t.table_name}'.")
            table_map[t.table_name] = t

        for t in self.tables:
            for fk in t.foreign_keys:
                if fk.ref_table not in table_map:
                    raise ValueError(
                        f"Integridad referencial fallida en '{t.table_name}.{fk.column}': "
                        f"la tabla referenciada '{fk.ref_table}' no existe en el catálogo."
                    )
                target_table = table_map[fk.ref_table]
                target_cols: Dict[str, ColumnMetadata] = {c.name: c for c in target_table.columns}
                if fk.ref_column not in target_cols:
                    raise ValueError(
                        f"Integridad referencial fallida en '{t.table_name}.{fk.column}': "
                        f"la columna '{fk.ref_table}.{fk.ref_column}' no existe."
                    )
                target_col = target_cols[fk.ref_column]
                is_pk = fk.ref_column in target_table.primary_key or "PRIMARY KEY" in target_col.constraints
                is_unique = "UNIQUE" in target_col.constraints
                if not (is_pk or is_unique):
                    raise ValueError(
                        f"Integridad referencial inválida en '{t.table_name}.{fk.column}' -> "
                        f"'{fk.ref_table}.{fk.ref_column}': la columna destino debe ser PRIMARY KEY o UNIQUE."
                    )
        return self

    @classmethod
    def from_json_file(cls, path: Path) -> "SchemaCatalog":
        """Carga y valida el catálogo de metadatos desde un archivo JSON."""
        raw_data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw_data, list):
            return cls(tables=raw_data)
        return cls.model_validate(raw_data)

    def get_table(self, table_name: str) -> Optional[TableMetadata]:
        """Obtiene los metadatos de una tabla por su nombre exacto."""
        for t in self.tables:
            if t.table_name == table_name:
                return t
        return None


class RetrievedSchema(BaseModel):
    """
    Contrato de interfaz 2 (Sección 1.3.1 del documento de diseño):
    Estructura generada por el módulo de recuperación semántica tras aplicar
    el algoritmo de poda y reparación de conectividad relacional en grafo.
    """

    tables: List[str] = Field(
        ...,
        description="Lista de tablas que conforman el subgrafo relacional conexo.",
    )
    ddl_context: str = Field(
        ...,
        description="Definiciones DDL simplificadas con tipos, comentarios y rutas de JOIN recomendadas.",
    )
    business_rules: List[str] = Field(
        default_factory=list,
        description="Reglas de mapeo semántico específicas de la DNPPr extraídas del subgrafo.",
    )
    seed_tables: List[str] = Field(
        default_factory=list,
        description="Tablas candidatas recuperadas directamente por similitud vectorial Top-K en ChromaDB.",
    )
    bridge_tables: List[str] = Field(
        default_factory=list,
        description="Tablas puente inyectadas por NetworkX para reparar la conectividad del subgrafo.",
    )
    similarity_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Puntajes de similitud coseno por tabla recuperada en la fase vectorial.",
    )
