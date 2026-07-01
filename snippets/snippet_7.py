from llama_index.core.node_parser import SentenceSplitter

splitter_small = SentenceSplitter(chunk_size=100, chunk_overlap=10)
splitter_large = SentenceSplitter(chunk_size=1024, chunk_overlap=50)