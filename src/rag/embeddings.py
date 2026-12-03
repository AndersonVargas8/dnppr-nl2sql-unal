"""
Cliente local de incrustaciones vectoriales (Embeddings) vía Ollama (`bge-m3`).
Cumple con RNF-01 (Soberanía de Datos: ejecución 100% local sin llamadas externas)
y es compatible con el protocolo `EmbeddingFunction` de ChromaDB.
"""

from typing import Any, Dict, List
import numpy as np
import requests
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space

from src.core.config import settings


class OllamaEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Función de embeddings compatible con ChromaDB que consume el endpoint local
    `POST {OLLAMA_BASE_URL}/api/embeddings` utilizando el modelo denso `bge-m3`
    (1024 dimensiones) y aplica normalización L2 unitaria a cada vector.
    """

    def __init__(
        self,
        base_url: str = settings.OLLAMA_BASE_URL,
        model_name: str = settings.EMBEDDING_MODEL,
        expected_dim: int = settings.EMBEDDING_DIMENSION,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.expected_dim = expected_dim
        self.timeout = timeout
        self._endpoint = f"{self.base_url}/api/embeddings"

    @staticmethod
    def name() -> str:
        """Nombre identificador de la función de embeddings para ChromaDB."""
        return "ollama_bge_m3"

    def default_space(self) -> Space:
        """Espacio métrico por defecto (similitud del coseno)."""
        return "cosine"

    def supported_spaces(self) -> List[Space]:
        """Espacios métricos soportados."""
        return ["cosine", "l2", "ip"]

    def get_config(self) -> Dict[str, Any]:
        """Configuración serializable para ChromaDB."""
        return {
            "base_url": self.base_url,
            "model_name": self.model_name,
            "expected_dim": self.expected_dim,
            "timeout": self.timeout,
        }

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "OllamaEmbeddingFunction":
        """Reconstruye la instancia desde la configuración serializada."""
        return OllamaEmbeddingFunction(
            base_url=config.get("base_url", settings.OLLAMA_BASE_URL),
            model_name=config.get("model_name", settings.EMBEDDING_MODEL),
            expected_dim=config.get("expected_dim", settings.EMBEDDING_DIMENSION),
            timeout=config.get("timeout", 60.0),
        )

    @staticmethod
    def _l2_normalize(vector: List[float]) -> List[float]:
        """Normaliza un vector a norma unitaria L2 (||v||_2 = 1.0)."""
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr.tolist()

    def _request_raw_embedding(self, text: str) -> List[float]:
        """Invoca `POST {OLLAMA_BASE_URL}/api/embeddings` para un fragmento de texto."""
        response = requests.post(
            self._endpoint,
            json={
                "model": self.model_name,
                "prompt": text,
                "keep_alive": -1,
                "options": {"num_gpu": 0},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        raw_embedding = payload.get("embedding")
        if not raw_embedding or not isinstance(raw_embedding, list):
            raise RuntimeError(
                f"Respuesta inválida desde Ollama ({self._endpoint}): no se encontró 'embedding'."
            )
        if self.expected_dim and len(raw_embedding) != self.expected_dim:
            raise ValueError(
                f"Dimensión de embedding inesperada desde '{self.model_name}': "
                f"esperado {self.expected_dim}, recibido {len(raw_embedding)}."
            )
        return raw_embedding

    def embed_single(self, text: str, max_chunk_chars: int = 4500) -> List[float]:
        """
        Genera y normaliza L2 el vector de 1024 dimensiones para un documento textual.
        Si el documento supera el buffer de tokens de una sola pasada de Ollama,
        aplica chunking semántico con encabezado compartido, mean-pooling y normalización L2.
        """
        if len(text) <= max_chunk_chars:
            try:
                return self._l2_normalize(self._request_raw_embedding(text))
            except requests.HTTPError:
                pass

        lines = text.splitlines()
        header = "\n".join(lines[:4])
        body_lines = lines[4:]

        chunks: List[str] = []
        current_lines: List[str] = [header]
        current_len = len(header)

        for line in body_lines:
            if current_len + len(line) + 1 > max_chunk_chars and len(current_lines) > 1:
                chunks.append("\n".join(current_lines))
                current_lines = [header, line]
                current_len = len(header) + len(line) + 1
            else:
                current_lines.append(line)
                current_len += len(line) + 1

        if len(current_lines) > 1 or not chunks:
            chunks.append("\n".join(current_lines))

        chunk_vectors = [
            np.asarray(self._request_raw_embedding(chunk), dtype=np.float32)
            for chunk in chunks
        ]
        mean_vec = np.mean(chunk_vectors, axis=0).tolist()
        return self._l2_normalize(mean_vec)

    def __call__(self, input: Documents) -> Embeddings:
        """Genera la lista de vectores L2-normalizados para un lote de documentos."""
        if isinstance(input, str):
            input_docs = [input]
        else:
            input_docs = list(input)

        embeddings: Embeddings = []
        for doc in input_docs:
            embeddings.append(self.embed_single(doc))
        return embeddings
