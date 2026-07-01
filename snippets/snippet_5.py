from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
transformer = LLMGraphTransformer(llm=llm)

graph_docs = transformer.convert_to_graph_documents(documents)
# graph_docs[i].nodes  -> entidades (EntityNode)
# graph_docs[i].relationships -> aristas tipadas