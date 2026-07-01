from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.pinecone import PineconeVectorStore

documents = SimpleDirectoryReader("data").load_data()

# alpha=0.5 balancea BM25 y vector search
vector_store = PineconeVectorStore(
    index_name="alexander",
    alpha=0.5,           # peso del componente vectorial
    hybrid_search=True,  # habilita BM25 en el mismo store
)

index = VectorStoreIndex.from_documents(
    documents,
    vector_store=vector_store,
)
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve("relationship between Alexander and Diogenes")