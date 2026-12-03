
import hashlib
import pymupdf
import chromadb

from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    PAPERS_DIR,
    VECTOR_DB_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    BATCH_SIZE,
    COLLECTION_NAME
)


# 1. Extract text from PDF files
def load_papers():

    pages = []

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {PAPERS_DIR}"
        )

    for pdf_path in pdf_files:

        print(f"\nLoading: {pdf_path.name}")

        with pymupdf.open(pdf_path) as document:

            print(f"Total pages: {len(document)}")

            for page_number, page in enumerate(document, start=1):

                text = page.get_text(sort=True).strip()

                if not text:
                    print(f"Warning: No text on page {page_number}")
                    continue

                pages.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number
                })

    return pages


# 2. Split pages into smaller chunks
def create_chunks(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []

    for page in pages:

        texts = splitter.split_text(page["text"])

        for index, text in enumerate(texts):

            identifier = (
                f"{page['source']}_{page['page']}_{index}_{text}"
            )

            chunk_id = hashlib.sha256(
                identifier.encode("utf-8")
            ).hexdigest()

            chunks.append({
                "id": chunk_id,
                "text": text,
                "metadata": {
                    "source": page["source"],
                    "page": page["page"],
                    "chunk_index": index
                }
            })

    return chunks


# 3. Generate embeddings and store in ChromaDB
def store_chunks(chunks):

    client = OpenAI(api_key=OPENAI_API_KEY)

    chroma_client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={"embedding_model": EMBEDDING_MODEL}
    )

    if collection.metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError("Existing collection uses a different embedding model.")

    # Skip chunks that are already stored
    existing_ids = set(collection.get(include=[])["ids"])

    new_chunks = [
        chunk for chunk in chunks
        if chunk["id"] not in existing_ids
    ]

    print(f"\nExisting chunks: {len(existing_ids)}")
    print(f"New chunks to embed: {len(new_chunks)}")

    for start in range(0, len(new_chunks), BATCH_SIZE):

        batch = new_chunks[start:start + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )

        embeddings = [
            item.embedding
            for item in sorted(response.data, key=lambda item: item.index)
        ]

        collection.upsert(
            ids=[chunk["id"] for chunk in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                chunk["metadata"] for chunk in batch
            ]
        )

        processed = min(
            start + BATCH_SIZE,
            len(new_chunks)
        )

        print(f"Stored {processed}/{len(new_chunks)} new chunks")

    print(f"\nTotal chunks in database: {collection.count()}")

    return collection


# 4. Run the ingestion pipeline
def main():

    print("=" * 50)
    print("MaskingLens: Document Ingestion")
    print("=" * 50)

    pages = load_papers()

    print(f"\nTotal extracted pages: {len(pages)}")

    chunks = create_chunks(pages)

    print(f"Total generated chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("No searchable text was extracted.")

    # Inspect a sample before embedding
    print("\nSample chunk:")
    print(chunks[0]["text"][:300])
    print("Metadata:", chunks[0]["metadata"])

    store_chunks(chunks)

    print("\nIngestion completed successfully!")


if __name__ == "__main__":
    main()
