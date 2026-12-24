from qdrant_client import QdrantClient, models


QDRANT_URL = "http://localhost:6333"


def connect_to_qdrant():

    return QdrantClient(url=QDRANT_URL)


def collection_has_chunks(client, collection_name):

    if not client.collection_exists(collection_name):
        return False

    return client.count(
        collection_name,
        exact=True
    ).count > 0


def save_chunks(
    client,
    chunks,
    dense_vectors,
    sparse_vectors,
    collection_name
):

    if not client.collection_exists(collection_name):

        client.create_collection(
            collection_name=collection_name,

            vectors_config={
                "dense": models.VectorParams(
                    size=len(dense_vectors[0]),
                    distance=models.Distance.COSINE
                )
            },

            sparse_vectors_config={

                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )

    points = []

    for index in range(len(chunks)):

        chunk = chunks[index]

        dense_vector = dense_vectors[index]
        sparse_vector = sparse_vectors[index]

        point = models.PointStruct(
            id=index,

            vector={
                "dense": dense_vector,

                "sparse": models.SparseVector(
                    indices=sparse_vector.indices.tolist(),
                    values=sparse_vector.values.tolist()
                )
            },

            payload={
                "page": chunk["page"],
                "text": chunk["text"]
            }
        )

        points.append(point)

    client.upsert(
        collection_name=collection_name,
        points=points
    )

    print(f"Hybrid data saved in {collection_name}!")


def search_chunks(
    client,
    dense_question_vector,
    sparse_question_vector,
    collection_name,
    limit=3,
    page_number=None
):

    query_filter = None

    if page_number is not None:

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="page",
                    match=models.MatchValue(value=page_number)
                )
            ]
        )

    sparse_vector = models.SparseVector(
        indices=sparse_question_vector.indices.tolist(),
        values=sparse_question_vector.values.tolist()
    )

    results = client.query_points(
        collection_name=collection_name,

        prefetch=[
            models.Prefetch(
                query=dense_question_vector,
                using="dense",
                limit=limit * 5,
                filter=query_filter
            ),

            models.Prefetch(
                query=sparse_vector,
                using="sparse",
                limit=limit * 5,
                filter=query_filter
            )
        ],

        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        limit=limit,
        with_payload=True
    )

    matching_chunks = []

    for point in results.points:

   
     page = point.payload["page"]
     text = point.payload["text"]

     matching_chunks.append({
        "page": page,
        "text": text
    })

    return matching_chunks