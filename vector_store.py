
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from uuid import uuid4


# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to Qdrant
client = QdrantClient(
    url="http://localhost:6333"
)

COLLECTION_NAME = "basic_rag_documents"


# Step 1: Create collection
def create_collection():

    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )

        print("Collection created successfully!")


# Step 2: Generate embeddings and store chunks
def store_chunks(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(texts).tolist()

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "page": chunk["page"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("Embeddings stored successfully!")


# Step 3: Retrieve relevant chunks
def retrieve_chunks(question, top_k=4):

    query_embedding = model.encode(question).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True
    )

    return results.points
