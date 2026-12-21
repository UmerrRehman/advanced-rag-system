
from qdrant_client import QdrantClient, models


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "psychology_of_learning"


def connect_to_qdrant():
    return QdrantClient(url=QDRANT_URL)

def collection_has_chunks(client):
    if not client.collection_exists(COLLECTION_NAME):
        return False

    return client.count(COLLECTION_NAME, exact=True).count > 0


def save_chunks(client, chunks, vectors):

    
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=len(vectors[0]),
            distance=models.Distance.COSINE
        )
    )
    


    
    points = []

    
    for index in range(len(chunks)):

        chunk = chunks[index]
        vector = vectors[index]

        point = models.PointStruct(
            id=index,
            vector=vector,
            payload={
                "page": chunk["page"],
                "text": chunk["text"]
            }
        )

        points.append(point)

    
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("Data has saved in Qdrant !")

def search_chunks(client, question_vector, limit=3):


    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=limit,
        with_payload=True
    )

    # Matching 
    matching_chunks = []

    for point in results.points:

        page = point.payload["page"]
        text = point.payload["text"]

        matching_chunks.append(
            f"Page {page}: {text}"
        )

    return matching_chunks
