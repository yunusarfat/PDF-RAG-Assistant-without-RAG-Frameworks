# src/chunker.py

import os


def create_chunks(
    pages,
    source_name,
    chunk_size=500,
    chunk_overlap=100
):
    """
    Create overlapping chunks from PDF pages.

    Each chunk contains:
        - chunk_id
        - page
        - source
        - text
    """

    chunks = []

    chunk_id = 0

    for page_data in pages:

        page_number = page_data["page"]
        text = page_data["text"]

        if not text.strip():
            continue

        words = text.split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "source": os.path.basename(source_name),
                    "text": chunk_text
                })

                chunk_id += 1

            # Move forward while keeping overlap
            start += chunk_size - chunk_overlap

    return chunks