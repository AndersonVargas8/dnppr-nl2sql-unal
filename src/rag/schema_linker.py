"""
Módulo de Vinculación Semántica de Esquema y Reparación Topológica en Grafo (Schema-Linking).
Implementa los requisitos RF-02 y RF-03 del diseño arquitectónico de la DNPPr:
- Fase 1: Recuperación vectorial densa Top-K sobre ChromaDB con embeddings BGE-M3.
- Fase 2: Poda y reparación de conectividad relacional en grafo no dirigido con NetworkX.
- Fase 3: Serialización DDL compacta enriquecida con reglas de negocio y rutas de JOIN.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chromadb
import networkx as nx

from src.core.config import settings
from src.rag.embeddings import OllamaEmbeddingFunction
from src.schemas.metadata import ColumnMetadata, SchemaCatalog, TableMetadata, RetrievedSchema


def build_table_document(table: TableMetadata, max_categorical_values: int = 40) -> str:
    """
    Construye un documento textual semánticamente rico para una tabla del catálogo,
    optimizado para la representación vectorial densa con BGE-M3 (1024 dimensiones).
    """
    lines: List[str] = []
    lines.append(f"TABLA: {table.table_name}")
    lines.append(f"DESCRIPCIÓN: {table.table_description}")
    lines.append(f"CLAVE PRIMARIA: {', '.join(table.primary_key)}")

    if table.foreign_keys:
        fk_strs = [
            f"{table.table_name}.{fk.column} -> {fk.ref_table}.{fk.ref_column}"
            for fk in table.foreign_keys
        ]
        lines.append(f"RELACIONES FOREIGN KEY (JOINS): {'; '.join(fk_strs)}")

    if getattr(table, "business_rules", None):
        lines.append(f"REGLAS DE NEGOCIO INSTITUCIONALES: {'; '.join(table.business_rules)}")

    compact_mode = len(table.columns) > 20
    all_aliases: List[str] = []
    col_lines: List[str] = []

    for col in table.columns:
        if col.name in ("created_at", "updated_at"):
            continue
        desc = col.description
        if compact_mode and len(desc) > 140 and "REGLA DE NEGOCIO:" not in desc:
            desc = desc.split(".")[0] + "."
        col_info = f"- {col.name} ({col.type}): {desc}"
        if col.semantic_aliases:
            aliases_str = ", ".join(col.semantic_aliases[:6] if compact_mode else col.semantic_aliases)
            col_info += f" | Alias: [{aliases_str}]"
            all_aliases.extend(col.semantic_aliases)
        if col.categorical_values:
            limit = 20 if compact_mode else max_categorical_values
            vals = col.categorical_values[:limit]
            vals_str = ", ".join(vals)
            if len(col.categorical_values) > limit:
                vals_str += f" (+{len(col.categorical_values) - limit})"
            col_info += f" | Valores: [{vals_str}]"
        col_lines.append(col_info)

    if all_aliases:
        unique_aliases = list(dict.fromkeys(all_aliases))
        lines.append(f"SINÓNIMOS DNPPr: {', '.join(unique_aliases)}")

    lines.append("COLUMNAS:")
    lines.extend(col_lines)

    return "\n".join(lines)


class GraphSchemaLinker:
    """
    Recuperador semántico de esquema y reparador topológico de conectividad mediante grafos.
    Conecta el almacén vectorial ChromaDB (`dnppr_schema_metadata`) con un grafo relacional
    no dirigido en NetworkX construido desde `data/metadata_schema.json`.
    """

    STUDENT_FACT_TABLES: Set[str] = {
        "historia_academica",
        "admision",
        "matricula",
        "linea_acta",
        "bloqueo",
        "egreso",
    }

    def __init__(
        self,
        catalog_path: Path = settings.METADATA_SCHEMA_PATH,
        chroma_host: str = settings.CHROMA_HOST,
        chroma_port: int = settings.CHROMA_PORT,
        collection_name: str = settings.CHROMA_COLLECTION_NAME,
        embedding_fn: Optional[OllamaEmbeddingFunction] = None,
    ) -> None:
        self.catalog: SchemaCatalog = SchemaCatalog.from_json_file(catalog_path)
        self.table_map: Dict[str, TableMetadata] = {
            t.table_name: t for t in self.catalog.tables
        }
        self.embedding_fn = embedding_fn or OllamaEmbeddingFunction()
        self.chroma_client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        self.collection_name = collection_name
        self.graph: nx.Graph = self._build_relational_graph()

    def _build_relational_graph(self) -> nx.Graph:
        """
        Construye el grafo no dirigido G = <V, E> a partir de todas las `foreign_keys`
        declaradas en `data/metadata_schema.json`, almacenando en cada arista los
        atributos `source_table`, `source_col`, `target_table`, `target_col` y `relationships`.
        """
        g = nx.Graph()
        for tname, tmeta in self.table_map.items():
            g.add_node(tname, metadata=tmeta)

        for tname, tmeta in self.table_map.items():
            for fk in tmeta.foreign_keys:
                ref_t = fk.ref_table
                if ref_t not in self.table_map or ref_t == tname:
                    continue

                # Peso menor para relaciones estructurales primarias y mayor para FKs secundarias/históricas
                edge_weight = 1.0
                if fk.column in ("spn_id", "plan_origen_id", "plan_anterior_id"):
                    edge_weight = 2.5

                rel_dict = {
                    "source_table": tname,
                    "source_col": fk.column,
                    "target_table": ref_t,
                    "target_col": fk.ref_column,
                }

                if g.has_edge(tname, ref_t):
                    existing = g[tname][ref_t]
                    existing["relationships"].append(rel_dict)
                    if edge_weight < existing["weight"]:
                        existing["weight"] = edge_weight
                        existing["source_table"] = tname
                        existing["source_col"] = fk.column
                        existing["target_table"] = ref_t
                        existing["target_col"] = fk.ref_column
                else:
                    g.add_edge(
                        tname,
                        ref_t,
                        source_table=tname,
                        source_col=fk.column,
                        target_table=ref_t,
                        target_col=fk.ref_column,
                        relationships=[rel_dict],
                        weight=edge_weight,
                    )
        return g

    def retrieve_candidates_from_vectordb(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Fase 1 (Recuperación Semántica Top-K):
        Consulta ChromaDB con el vector denso BGE-M3 de la pregunta en lenguaje natural
        y retorna las `top_k` tablas más relevantes que superen `similarity_threshold`.
        """
        collection = self.chroma_client.get_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
        )
        results = collection.query(
            query_texts=[query],
            n_results=min(top_k, len(self.table_map)),
            include=["distances", "metadatas"],
        )

        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]

        candidates: List[str] = []
        scores: Dict[str, float] = {}

        for table_id, dist in zip(ids, distances):
            # En espacio coseno de ChromaDB: distance = 1 - cosine_similarity
            sim = float(max(0.0, 1.0 - float(dist)))
            scores[table_id] = round(sim, 4)
            if sim >= similarity_threshold:
                candidates.append(table_id)

        # Fallback de seguridad: si ningún candidato supera el umbral alto, conservar al menos top-2
        if not candidates and ids:
            candidates = list(ids[:2])

        return candidates, scores

    def repair_subgraph_connectivity(
        self,
        seed_tables: List[str],
        query: str = "",
        max_tables: int = 7,
    ) -> Tuple[List[str], List[str]]:
        """
        Fase 2 (Reconstrucción de Subgrafo Conexo con NetworkX):
        - Evalúa las tablas candidatas en el grafo relacional G = <V, E>.
        - Resuelve trampas de unión (chasm/fan traps) e inyecta tablas puente indispensables
          mediante caminos más cortos (`nx.shortest_path`) hasta lograr 1 única componente conexa.
        """
        active_nodes: Set[str] = {t for t in seed_tables if t in self.graph}
        bridge_nodes: List[str] = []

        if not active_nodes:
            return [], []

        query_lower = query.lower()

        # Regla estructural 1: Si se consulta por facultad o sede junto con tablas estudiantiles
        # (historia_academica, admision, matricula, egreso, bloqueo, linea_acta),
        nivel_keywords = (
            "nivel", "formacion", "formación", "pregrado", "posgrado",
            "maestria", "maestría", "doctorado", "especializacion", "especialización",
        )
        if any(kw in query_lower for kw in nivel_keywords):
            if "nivel" not in active_nodes:
                active_nodes.add("nivel")
                bridge_nodes.append("nivel")
            if "programa" not in active_nodes:
                active_nodes.add("programa")
                bridge_nodes.append("programa")

        # la ruta jerárquica curricular obligatoria es `tabla -> programa -> facultad -> sede`
        # (evita el falso join por `spn_id`, que es NULL para todos los estudiantes regulares).
        if "facultad" in query_lower and "facultad" not in active_nodes:
            active_nodes.add("facultad")
            bridge_nodes.append("facultad")

        if ("programa" in query_lower or "carrera" in query_lower) and "programa" not in active_nodes:
            active_nodes.add("programa")
            bridge_nodes.append("programa")

        sede_keywords = (
            "sede", "bogotá", "bogota", "medellín", "medellin", "manizales",
            "palmira", "orinoquía", "orinoquia", "amazonía", "amazonia",
            "caribe", "tumaco", "de la paz", "spn",
        )
        if any(kw in query_lower for kw in sede_keywords) and "sede" not in active_nodes:
            active_nodes.add("sede")
            bridge_nodes.append("sede")

        if ("facultad" in active_nodes or "sede" in active_nodes) and (
            active_nodes & self.STUDENT_FACT_TABLES
        ):
            for hierarchical_bridge in ("programa", "facultad"):
                if hierarchical_bridge not in active_nodes:
                    active_nodes.add(hierarchical_bridge)
                    bridge_nodes.append(hierarchical_bridge)

        # Regla estructural 1b: Expansión ascendente obligatoria de jerarquía institucional.
        # Si `programa` está activo, forzar inclusión de `facultad` y `sede` (y `nivel`).
        if "programa" in active_nodes:
            for parent_cat in ("nivel", "facultad", "sede"):
                if parent_cat not in active_nodes:
                    active_nodes.add(parent_cat)
                    bridge_nodes.append(parent_cat)
        # Si `facultad` está activa, forzar inclusión de `sede`.
        if "facultad" in active_nodes and "sede" not in active_nodes:
            active_nodes.add("sede")
            bridge_nodes.append("sede")

        # Regla estructural 2: Si `subacceso` está activo y se consulta por macro-modalidad PAES/PEAMA/PAET,
        # asegurar que `tipo_subacceso` esté presente en el subgrafo.
        if "subacceso" in active_nodes and any(
            k in query_lower for k in ("paes", "peama", "paet", "modalidad")
        ):
            if "tipo_subacceso" not in active_nodes:
                active_nodes.add("tipo_subacceso")
                bridge_nodes.append("tipo_subacceso")

        # Regla estructural 3: Si `bloqueo` está activo, asegurar su catálogo `tipo_bloqueo`
        if "bloqueo" in active_nodes and (
            "bloqueo" in query_lower or "reserva" in query_lower or "causal" in query_lower
        ):
            if "tipo_bloqueo" not in active_nodes:
                active_nodes.add("tipo_bloqueo")
                bridge_nodes.append("tipo_bloqueo")

        # Reparación iterativa de componentes desconectadas mediante caminos más cortos (Steiner Tree aprox.)
        subg = self.graph.subgraph(active_nodes)
        while not nx.is_connected(subg):
            components = [list(c) for c in nx.connected_components(subg)]
            best_path: Optional[List[str]] = None
            best_cost = float("inf")

            # Buscar el camino más corto entre cualquier par de componentes distintas
            for i in range(len(components)):
                for j in range(i + 1, len(components)):
                    for u in components[i]:
                        for v in components[j]:
                            try:
                                path = nx.shortest_path(self.graph, source=u, target=v, weight="weight")
                                cost = nx.path_weight(self.graph, path, weight="weight")
                                if cost < best_cost:
                                    best_cost = cost
                                    best_path = path
                            except nx.NetworkXNoPath:
                                continue

            if not best_path:
                break

            for node in best_path[1:-1]:
                if node not in active_nodes:
                    active_nodes.add(node)
                    bridge_nodes.append(node)

            subg = self.graph.subgraph(active_nodes)

        # Poda controlada de hojas redundantes si el subgrafo supera `max_tables`
        # (preservando siempre la conexidad del subgrafo y las tablas núcleo).
        if len(active_nodes) > max_tables:
            core_nodes: Set[str] = set()
            if seed_tables:
                core_nodes.add(seed_tables[0])
            for t in list(active_nodes):
                if t.replace("_", " ") in query_lower:
                    core_nodes.add(t)
            if "papa" in query_lower or "activo" in query_lower or "estudiante" in query_lower:
                if "historia_academica" in active_nodes:
                    core_nodes.add("historia_academica")
            if any(k in query_lower for k in ("peama", "paes", "paet", "especial")):
                if "subacceso" in active_nodes:
                    core_nodes.add("subacceso")
                if "tipo_subacceso" in active_nodes:
                    core_nodes.add("tipo_subacceso")
            if any(k in query_lower for k in sede_keywords):
                if "sede" in active_nodes:
                    core_nodes.add("sede")
                if active_nodes & self.STUDENT_FACT_TABLES:
                    for t in ("programa", "facultad"):
                        if t in active_nodes:
                            core_nodes.add(t)
            if "programa" in active_nodes:
                core_nodes.add("programa")
                for parent_cat in ("nivel", "facultad", "sede"):
                    if parent_cat in active_nodes:
                        core_nodes.add(parent_cat)
            if any(k in query_lower for k in nivel_keywords):
                for t in ("nivel", "programa"):
                    if t in active_nodes:
                        core_nodes.add(t)
            if "facultad" in query_lower or "programa" in query_lower or "carrera" in query_lower:
                for t in ("facultad", "programa"):
                    if t in active_nodes:
                        core_nodes.add(t)
            if any(k in query_lower for k in ("bloqueo", "reserva", "causal", "retiro")):
                for t in ("bloqueo", "tipo_bloqueo"):
                    if t in active_nodes:
                        core_nodes.add(t)

            # Proteger también los nodos puente que conectan a `core_nodes` entre sí
            protected: Set[str] = set(core_nodes)
            core_list = list(core_nodes)
            for i in range(len(core_list)):
                for j in range(i + 1, len(core_list)):
                    try:
                        path = nx.shortest_path(
                            self.graph.subgraph(active_nodes),
                            source=core_list[i],
                            target=core_list[j],
                            weight="weight",
                        )
                        protected.update(path)
                    except nx.NetworkXNoPath:
                        pass

            # 1) Podar semillas secundarias en orden inverso de score hasta cumplir `max_tables`
            for candidate in reversed(seed_tables):
                if len(active_nodes) <= max_tables:
                    break
                if candidate in active_nodes and candidate not in protected:
                    test_nodes = active_nodes - {candidate}
                    if test_nodes and nx.is_connected(self.graph.subgraph(test_nodes)):
                        active_nodes.remove(candidate)

            # 2) Eliminar siempre puentes huérfanos que habían sido agregados solo para semillas podadas
            for bnode in reversed(list(bridge_nodes)):
                if bnode in active_nodes and bnode not in protected:
                    test_nodes = active_nodes - {bnode}
                    if test_nodes and nx.is_connected(self.graph.subgraph(test_nodes)):
                        active_nodes.remove(bnode)

        # Garantía incondicional de inclusión de catálogos padre de `programa` y expansión ascendente
        if "programa" in active_nodes:
            for parent_cat in ("nivel", "facultad", "sede"):
                if parent_cat not in active_nodes:
                    active_nodes.add(parent_cat)
                    if parent_cat not in bridge_nodes:
                        bridge_nodes.append(parent_cat)
        if "facultad" in active_nodes and "sede" not in active_nodes:
            active_nodes.add("sede")
            if "sede" not in bridge_nodes:
                bridge_nodes.append("sede")

        # Ordenar las tablas finales preservando primero semillas y luego puentes
        final_tables: List[str] = []
        for t in seed_tables:
            if t in active_nodes and t not in final_tables:
                final_tables.append(t)
        for t in bridge_nodes:
            if t in active_nodes and t not in final_tables:
                final_tables.append(t)
        for t in sorted(active_nodes):
            if t not in final_tables:
                final_tables.append(t)

        final_bridges = [t for t in final_tables if t not in seed_tables]
        return final_tables, final_bridges

    def extract_business_rules(self, tables: List[str]) -> List[str]:
        """Extrae todas las cláusulas `REGLA DE NEGOCIO:` presentes en las tablas del subgrafo."""
        rules: List[str] = []
        for tname in tables:
            tmeta = self.table_map.get(tname)
            if not tmeta:
                continue
            if getattr(tmeta, "business_rules", None):
                for brule in tmeta.business_rules:
                    rules.append(f"[{tname}] {brule}")
            for col in tmeta.columns:
                if "REGLA DE NEGOCIO:" in col.description:
                    parts = col.description.split("REGLA DE NEGOCIO:", 1)
                    rule_text = parts[1].strip()
                    rules.append(f"[{tname}.{col.name}] {rule_text}")
        return rules

    def serialize_subgraph_ddl(self, tables: List[str]) -> str:
        """
        Fase 3 (Serialización DDL Compacta para el SLM):
        Renderiza las tablas del subgrafo conexo en formato `CREATE TABLE` limpio
        con comentarios semánticos, valores categóricos, reglas de negocio y una
        sección explícita `-- RUTAS DE JOIN RECOMENDADAS:` derivada de las aristas.
        """
        table_set: Set[str] = set(tables)
        ddl_blocks: List[str] = []

        for tname in tables:
            tmeta = self.table_map[tname]
            lines: List[str] = []
            lines.append(f"-- Tabla: {tmeta.table_name}")
            lines.append(f"-- Descripción: {tmeta.table_description}")
            lines.append(f"CREATE TABLE `{tmeta.table_name}` (")

            col_defs: List[str] = []
            for col in tmeta.columns:
                null_str = "NOT NULL" if not col.nullable else "DEFAULT NULL"
                if col.name in ("created_at", "updated_at"):
                    col_defs.append(f"  `{col.name}` {col.type} {null_str}")
                    continue

                short_desc = col.description.split(".")[0].strip()
                if len(short_desc) > 75:
                    short_desc = short_desc[:72] + "..."
                comment_parts: List[str] = [short_desc]

                if col.categorical_values:
                    sample_vals = [
                        v for v in col.categorical_values if len(v) <= 35
                    ][:6]
                    if sample_vals:
                        vals_str = ", ".join(f"'{v}'" for v in sample_vals)
                        comment_parts.append(f"Ej: [{vals_str}]")

                full_comment = " | ".join(comment_parts).replace("'", '"')
                col_defs.append(f"  `{col.name}` {col.type} {null_str} COMMENT '{full_comment}'")

            pks = ", ".join(f"`{pk}`" for pk in tmeta.primary_key)
            col_defs.append(f"  PRIMARY KEY ({pks})")

            for fk in tmeta.foreign_keys:
                if fk.ref_table in table_set:
                    col_defs.append(
                        f"  FOREIGN KEY (`{fk.column}`) REFERENCES `{fk.ref_table}` (`{fk.ref_column}`)"
                    )

            lines.append(",\n".join(col_defs))
            lines.append(");")
            ddl_blocks.append("\n".join(lines))

        # Construir sección explícita de rutas de JOIN recomendadas a partir de las aristas del subgrafo
        join_lines: List[str] = ["-- RUTAS DE JOIN RECOMENDADAS:"]
        subg = self.graph.subgraph(tables)
        seen_joins: Set[str] = set()
        has_hierarchical_sede_path = {"programa", "facultad", "sede"}.issubset(table_set)
        for u, v, data in subg.edges(data=True):
            for rel in data.get("relationships", [data]):
                src_t = rel["source_table"]
                src_c = rel["source_col"]
                tgt_t = rel["target_table"]
                tgt_c = rel["target_col"]
                # Evitar sugerir historia_academica.spn_id = sede.id cuando existe la ruta jerárquica programa -> facultad -> sede
                if (
                    has_hierarchical_sede_path
                    and src_t == "historia_academica"
                    and src_c == "spn_id"
                    and tgt_t == "sede"
                ):
                    continue
                join_expr = f"-- {src_t}.{src_c} = {tgt_t}.{tgt_c}"
                if join_expr not in seen_joins:
                    seen_joins.add(join_expr)
                    join_lines.append(join_expr)

        rules = self.extract_business_rules(tables)
        if rules:
            join_lines.append("")
            join_lines.append("-- REGLAS DE NEGOCIO INSTITUCIONALES (DNPPr):")
            for r in rules:
                join_lines.append(f"-- * {r}")

        return "\n\n".join(ddl_blocks) + "\n\n" + "\n".join(join_lines)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        max_tables: int = 8,
    ) -> RetrievedSchema:
        """Alias de `link_schema` para recuperar el subesquema DDL conexo dada una pregunta."""
        return self.link_schema(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            max_tables=max_tables,
        )

    def link_schema(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        max_tables: int = 8,
    ) -> RetrievedSchema:
        """
        Ejecuta el pipeline completo de Schema-Linking (Fases 1, 2 y 3) y retorna
        el contrato tipado `RetrievedSchema`.
        """
        seed_tables, scores = self.retrieve_candidates_from_vectordb(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        connected_tables, bridge_tables = self.repair_subgraph_connectivity(
            seed_tables=seed_tables,
            query=query,
            max_tables=max_tables,
        )
        ddl_context = self.serialize_subgraph_ddl(connected_tables)
        business_rules = self.extract_business_rules(connected_tables)

        return RetrievedSchema(
            tables=connected_tables,
            ddl_context=ddl_context,
            business_rules=business_rules,
            seed_tables=[t for t in seed_tables if t in connected_tables],
            bridge_tables=bridge_tables,
            similarity_scores=scores,
        )
