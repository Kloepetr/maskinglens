
import chromadb
from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    VECTOR_DB_DIR,
    COLLECTION_NAME,
    TOP_K
)


# 1. Connect to the existing vector database
def get_collection():

    chroma_client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = chroma_client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    return collection


# 2. Convert the user's question into an embedding
def embed_query(query):

    client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query
    )

    return response.data[0].embedding


# 3. Retrieve relevant research passages
def retrieve(query, top_k=TOP_K):

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError("Vector database is empty.")

    if collection.metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError("Embedding model does not match database.")

    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    passages = []

    for i in range(len(results["ids"][0])):

        passages.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"],
            "chunk_index": results["metadatas"][0][i]["chunk_index"],
            "distance": results["distances"][0][i]
        })

    return passages


# 4. Display retrieval results
def display_results(passages):

    for rank, passage in enumerate(passages, start=1):

        print("\n" + "=" * 60)
        print(f"Result {rank}")
        print("=" * 60)

        print(f"Source: {passage['source']}")
        print(f"Page: {passage['page']}")
        print(f"Chunk: {passage['chunk_index']}")
        print(f"Distance: {passage['distance']:.4f}")

        print("\nRetrieved text:")
        print(passage["text"])


# 5. Interactive retrieval testing
def main():

    print("=" * 60)
    print("MaskingLens: Semantic Retrieval")
    print("=" * 60)

    collection = get_collection()

    print(f"Available chunks: {collection.count()}")
    print(f"Retrieval Top-K: {TOP_K}")

    while True:

        query = input("\nEnter a research question (or 'exit'): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        passages = retrieve(query)

        display_results(passages)


if __name__ == "__main__":
    main()
