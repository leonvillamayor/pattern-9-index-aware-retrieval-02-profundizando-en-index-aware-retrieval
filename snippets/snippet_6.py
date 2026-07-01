# Pseudo-API de un GraphRAG retriever
result = graph_retriever.retrieve(
    query="¿Qué causó la caída de Alhambra?",
    top_k_nodes=10,
    expand_relations=2,        # salta N aristas desde cada nodo inicial
    include_parent_summaries=True
)