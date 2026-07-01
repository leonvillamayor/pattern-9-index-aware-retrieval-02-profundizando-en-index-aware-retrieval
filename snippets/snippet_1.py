from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.core.indices.query.query_transform import HyDEQueryTransform

index = VectorStoreIndex.from_documents(documents)
base_engine = index.as_query_engine()

hyde = HyDEQueryTransform(include_original=True)
hyde_engine = TransformQueryEngine(base_engine, query_transform=hyde)

response = hyde_engine.query(
    "atraccion historica a menos de 2 horas en tren desde Madrid"
)