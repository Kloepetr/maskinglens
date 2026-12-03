
from openai import OpenAI
from config import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    EMBEDDING_MODEL
)

def main():
    print("Starting API test...")

    if not OPENAI_API_KEY:
        raise ValueError("Missing API key. Check .env")

    print("API key loaded successfully.")

    client = OpenAI(api_key=OPENAI_API_KEY)

    print("Testing language model:", OPENAI_MODEL)

    response = client.responses.create(
        model=OPENAI_MODEL,
        input="Explain RAG in one sentence.",
        store=False
    )

    print("Response:", response.output_text)

    print("\nTesting embedding model...")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input="ADHD masking in women"
    )

    print("Embedding dimensions:",
          len(response.data[0].embedding))

    print("\nAll API tests passed!")

if __name__ == "__main__":
    main()
