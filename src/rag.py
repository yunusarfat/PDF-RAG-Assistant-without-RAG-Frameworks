# src/rag.py


def build_context(results):
    """
    Convert retrieved chunks into context
    that will be given to the LLM.
    """

    if not results:
        return ""

    context_parts = []

    for citation_number, result in enumerate(
        results,
        start=1
    ):

        part = (
            f"[{citation_number}] "
            f"Page {result['page']}, "
            f"Chunk {result['chunk_id']}\n\n"
            f"{result['text']}"
        )

        context_parts.append(part)

    return "\n\n".join(context_parts)


def format_sources(results):
    """
    Format sources for display to the user.
    """

    if not results:
        return "No relevant sources found."

    sources = []

    for result in results:

        source = (
            f"[Page {result['page']}, "
            f"Chunk {result['chunk_id']}] "
            f"Score: {result['score']:.3f}"
        )

        sources.append(source)

    return "\n".join(sources)