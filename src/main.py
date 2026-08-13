# src/main.py

import json
import os

from config import (
    PDF_PATH,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    SIMILARITY_THRESHOLD
)

from pdf_loader import load_pdf
from cleaner import clean_text
from chunker import create_chunks
from embedder import Embedder
from vector_store import create_index, save_index
from retriever import Retriever
from rag import build_context, format_sources
from llm import LLM


def prepare_document(pdf_path=PDF_PATH):

    print("\n================================")
    print("       PDF PROCESSING")
    print("================================\n")

    # 1. Extract PDF text
    print("Loading PDF...")

    pages = load_pdf(pdf_path)

    print(
        f"Pages extracted: {len(pages)}"
    )

    # 2. Clean text
    print("\nCleaning text...")

    for page in pages:

        page["text"] = clean_text(
            page["text"]
        )

    # 3. Create chunks
    print("Creating chunks...")

    chunks = create_chunks(
        pages=pages,
        source_name=pdf_path,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    print(
        f"Chunks created: {len(chunks)}"
    )

    # 4. Embeddings
    print("\nLoading embedding model...")

    embedder = Embedder()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Creating embeddings...")

    embeddings = embedder.encode_documents(
        texts
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    # 5. FAISS
    print("\nCreating FAISS index...")

    index = create_index(
        embeddings
    )

    print(
        f"Vectors stored: {index.ntotal}"
    )

    # 6. Save index
    os.makedirs(
        "index",
        exist_ok=True
    )

    save_index(
        index,
        FAISS_INDEX_PATH
    )

    # 7. Save metadata
    os.makedirs(
        "metadata",
        exist_ok=True
    )

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Metadata saved to: {METADATA_PATH}"
    )

    return index, chunks, embedder


def load_existing_document():

    import faiss

    print("\nLoading existing FAISS index...")

    index = faiss.read_index(
        FAISS_INDEX_PATH
    )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    embedder = Embedder()

    return index, chunks, embedder


def main():

    print("\n")
    print("========================================")
    print("             PDF RAG SYSTEM")
    print("========================================")


    # ------------------------------------
    # Load or build document index
    # ------------------------------------

    if (
        os.path.exists(FAISS_INDEX_PATH)
        and os.path.exists(METADATA_PATH)
    ):

        print("\nExisting index found.")

        choice = input(
            "Rebuild index from PDF? (y/n): "
        ).strip().lower()

        if choice == "y":

            index, chunks, embedder = (
                prepare_document()
            )

        else:

            index, chunks, embedder = (
                load_existing_document()
            )

    else:

        index, chunks, embedder = (
            prepare_document()
        )


    # ------------------------------------
    # LLM
    # ------------------------------------

    llm = LLM()


    # ------------------------------------
    # Question loop
    # ------------------------------------

    while True:

        print("\n")
        print("----------------------------------------")

        question = input(
            "Ask a question "
            "(or type 'exit'): "
        ).strip()


        if question.lower() == "exit":

            print("\nGoodbye!")

            break


        if not question:

            continue


        # --------------------------------
        # Query embedding
        # --------------------------------

        query_embedding = embedder.encode_query(
            question
        )


        # --------------------------------
        # Similarity search
        # --------------------------------

        retriever = Retriever(
            index=index,
            metadata=chunks,
            top_k=TOP_K,
            threshold=SIMILARITY_THRESHOLD
        )

        results = retriever.search(
            query_embedding
        )


        # --------------------------------
        # Threshold result
        # --------------------------------

        if not results:

            print(
                "\nNo relevant information "
                "was found in the PDF."
            )

            continue


        # --------------------------------
        # Display retrieved chunks
        # --------------------------------

        print("\n")
        print("================================")
        print("       RETRIEVED CHUNKS")
        print("================================")

        for result in results:

            print(
                f"\nPage {result['page']} | "
                f"Chunk {result['chunk_id']} | "
                f"Score {result['score']:.3f}"
            )

            print(
                result["text"][:300]
                + "..."
            )


        # --------------------------------
        # Build context
        # --------------------------------

        context = build_context(
            results
        )


        # --------------------------------
        # LLM
        # --------------------------------

        print("\nGenerating answer...")

        answer = llm.generate_answer(
            question=question,
            context=context
        )


        # --------------------------------
        # Answer
        # --------------------------------

        print("\n")
        print("================================")
        print("             ANSWER")
        print("================================\n")

        print(answer)


        # --------------------------------
        # Sources
        # --------------------------------

        print("\n")
        print("================================")
        print("            SOURCES")
        print("================================\n")

        print(
            format_sources(results)
        )


if __name__ == "__main__":
    main()