import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

with open ("knowledge.txt","r",encoding="utf-8") as file:
    text = file.read()

documents = text.split("\n")
documents = [doc for doc in documents if doc.strip() !=""]

embeddings = model.encode(documents).tolist()

client = chromadb.Client()
collection = client.create_collection("knowledge")

for i , doc in enumerate(documents):
    collection.add(
        ids=[str(i)],
        documents=[doc],
        embeddings=[embeddings[i]]
    )

query = "What is FastApi?"

query_embedding = model.encode([query]).tolist()[0]

result = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

for doc in result["documents"][0]:
    print(doc)