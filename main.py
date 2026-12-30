from pathlib import Path

from src.pdf_loader import PDFLoader
from src.text_chunker import TextChunker
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore
from src.search_service import SearchService


def main():

    pdf_path = Path(__file__).parent / "documents" / "Experiance_letter.pdf"

    # 1. Load PDF
    loader = PDFLoader()
    documents = loader.load(pdf_path)

    print(f"Pages loaded: {len(documents)}")

    # 2. Split into chunks
    chunker = TextChunker(
        chunk_size=500,
        overlap=100
    )

    chunks = chunker.split(documents)

    print(f"Chunks created: {len(chunks)}")

    if not chunks:
        print("No extractable text found.")
        return

    # 3. Generate embeddings
    embedding_service = EmbeddingService()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_service.generate(texts)

    # 4. Store vectors
    vector_store = VectorStore()

    vector_store.add_documents(chunks, embeddings)

    # 5. Initialize search
    search_service = SearchService(
        embedding_service,
        vector_store
    )

    print("\nPDF Semantic Search Ready!")

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = search_service.search(question)

        for i, text in enumerate(
            results["documents"][0]
        ):

            page = results["metadatas"][0][i]["page"]
            distance = results["distances"][0][i]

            print(f"\nResult {i + 1}")
            print(f"Page: {page}")
            print(f"Cosine distance: {distance:.4f}")
            print(text)


if __name__ == "__main__":
    main()