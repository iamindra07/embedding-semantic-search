import chromadb
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.Client()
collection = client.create_collection("knowledge_base")

documents = [
    "Machine learning is a subset of AI",
    "RAG combines retrival with generation"
]

embeddings = model.encode(documents).tolist()
for i, doc in enumerate (documents):
    collection.add(
        ids=[str(i)],
        documents=[doc],
        embeddings=[embeddings[i]]
    )

query = "What is RAG?"

query_embedding = model.encode([query]).tolist()[0]

results = collection.query(
    query_embeddings= [query_embedding],
    n_results=2
)
print(results["documents"])