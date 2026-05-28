from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "Machine learning is AI",
    "FastAPI is used for backend APIs",
    "RAG improves LLM responses"
]

embeddings = model.encode(sentences)

print(embeddings.shape)