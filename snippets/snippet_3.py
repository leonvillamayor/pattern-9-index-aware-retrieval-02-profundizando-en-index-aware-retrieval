from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle
from typing import List

class HybridRetriever(BaseRetriever):
    """Combina BM25 y vector search con un alpha."""

    def __init__(self, vector_retriever, bm25_retriever, alpha: float = 0.5):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.alpha = alpha
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle):
        vec_nodes = self.vector_retriever.retrieve(query_bundle)
        bm_nodes = self.bm25_retriever.retrieve(query_bundle)

        # Normalizamos scores a [0,1] antes de promediar
        vec_scores = {n.node.node_id: n.score for n in vec_nodes}
        bm_scores = {n.node.node_id: n.score for n in bm_nodes}

        all_ids = set(vec_scores) | set(bm_scores)
        combined = []
        for nid in all_ids:
            v = vec_scores.get(nid, 0.0)
            b = bm_scores.get(nid, 0.0)
            combined.append((nid, self.alpha * v + (1 - self.alpha) * b))

        # Reconstruimos NodeWithScore y ordenamos
        id_to_node = {n.node.node_id: n for n in vec_nodes + bm_nodes}
        ranked = sorted(combined, key=lambda x: x[1], reverse=True)
        return [id_to_node[nid] for nid, _ in ranked]