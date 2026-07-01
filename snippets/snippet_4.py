"""
Pattern 9 — Index-Aware Retrieval
Episodio 2: Hybrid Search (BM25 + Embeddings con parámetro alpha)

El problema del "lost-in-the-mean":
    Cuando resumimos un chunk largo en un único vector, los detalles
    puntuales (nombres raros, cifras, términos técnicos) se diluyen.
    BM25 rescata esos detalles porque opera a nivel de tokens.
    La búsqueda híbrida combina lo mejor de ambos mundos.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. Corpus de ejemplo
# ---------------------------------------------------------------------------
CORPUS: list[dict] = [
    {
        "id": "doc1",
        "title": "Resumen ejecutivo: transformación digital 2024",
        "text": (
            "La transformación digital en 2024 se centra en la adopción de "
            "inteligencia artificial generativa, el rediseño de procesos y la "
            "modernización del dato corporativo."
        ),
    },
    {
        "id": "doc2",
        "title": "Cifras concretas del sector retail",
        "text": (
            "Según el informe de Gartner 2024, el 67% de las empresas retail "
            "europeas superó los 2,1M€ de inversión en IA, con un ROI medio "
            "del 14% en el primer año."
        ),
    },
    {
        "id": "doc3",
        "title": "Estrategia general de IA",
        "text": (
            "Una estrategia de inteligencia artificial requiere una gobernanza "
            "clara, talento especializado y una arquitectura de datos sólida."
        ),
    },
    {
        "id": "doc4",
        "title": "Detalle técnico: MLOps",
        "text": (
            "MLOps cubre el ciclo de vida del modelo: entrenamiento, "
            "versionado, despliegue continuo, monitorización y reentrenamiento."
        ),
    },
]


# ---------------------------------------------------------------------------
# 2. Utilidades de tokenización (simple pero suficiente para BM25)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


# ---------------------------------------------------------------------------
# 3. Estructuras del índice híbrido
# ---------------------------------------------------------------------------
@dataclass
class HybridIndex:
    docs: list[dict]
    bm25: BM25Okapi
    bm25_scores_norm: np.ndarray          # BM25 normalizado [0,1]
    embeddings: np.ndarray                # (N, dim) normalizados
    embedder: SentenceTransformer


def build_hybrid_index(
    docs: Iterable[dict],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> HybridIndex:
    docs = list(docs)
    if not docs:
        raise ValueError("El corpus no puede estar vacío.")

    # --- BM25 ---
    tokenized_corpus = [tokenize(d["text"]) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    # --- Embeddings ---
    embedder = SentenceTransformer(model_name)
    texts = [f"{d['title']}. {d['text']}" for d in docs]
    embeddings = embedder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,   # coseno == producto punto
        show_progress_bar=False,
    )
    return HybridIndex(
        docs=docs,
        bm25=bm25,
        bm25_scores_norm=np.zeros(len(docs)),  # se rellena por query
        embeddings=embeddings,
        embedder=embedder,
    )


# ---------------------------------------------------------------------------
# 4. Búsqueda híbrida con parámetro alpha
# ---------------------------------------------------------------------------
def _minmax(arr: np.ndarray) -> np.ndarray:
    """Normaliza un vector a [0, 1]. Si es constante, devuelve 0.5."""
    lo, hi = float(arr.min()), float(arr.max())
    if math.isclose(hi, lo):
        return np.full_like(arr, 0.5, dtype=float)
    return (arr - lo) / (hi - lo)


def hybrid_search(
    index: HybridIndex,
    query: str,
    alpha: float = 0.5,
    top_k: int = 3,
) -> list[dict]:
    """
    Combina BM25 y similitud coseno de embeddings.

    score_final = alpha * bm25_norm + (1 - alpha) * coseno_norm

    alpha = 1.0  -> solo léxico (BM25)
    alpha = 0.0  -> solo semántico (embeddings)
    alpha = 0.5  -> equilibrio
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha debe estar en [0, 1]")

    # --- BM25 ---
    bm25_scores = np.array(
        index.bm25.get_scores(tokenize(query)),
        dtype=float,
    )
    bm25_norm = _minmax(bm25_scores)

    # --- Embeddings (coseno = producto punto porque están normalizados) ---
    q_vec = index.embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    cos_scores = index.embeddings @ q_vec
    cos_norm = _minmax(cos_scores)

    # --- Combinación ---
    final = alpha * bm25_norm + (1.0 - alpha) * cos_norm

    order = np.argsort(-final)[:top_k]
    return [
        {
            "rank": i + 1,
            "id": index.docs[j]["id"],
            "title": index.docs[j]["title"],
            "bm25": float(bm25_norm[j]),
            "cosine": float(cos_norm[j]),
            "score": float(final[j]),
        }
        for i, j in enumerate(order)
    ]


# ---------------------------------------------------------------------------
# 5. Demostración: lost-in-the-mean vs. hybrid rescue
# ---------------------------------------------------------------------------
def demo() -> None:
    index = build_hybrid_index(CORPUS)

    # Query con un término raro: un informe específico.
    query = "¿Qué dice el informe de Gartner 2024 sobre inversión en IA?"

    for alpha, label in [
        (0.0, "Solo embeddings (alpha=0.0)"),
        (1.0, "Solo BM25 (alpha=1.0)"),
        (0.5, "Híbrido equilibrado (alpha=0.5)"),
    ]:
        print(f"\n=== {label} ===")
        for hit in hybrid_search(index, query, alpha=alpha, top_k=3):
            print(
                f"  #{hit['rank']}  score={hit['score']:.3f}  "
                f"(bm25={hit['bm25']:.2f}, cos={hit['cosine']:.2f})  "
                f"-> {hit['id']}: {hit['title']}"
            )


if __name__ == "__main__":
    demo()