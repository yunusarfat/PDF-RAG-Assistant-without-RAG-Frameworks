import os
import sys

import streamlit as st


# ============================================================
# MAKE SRC IMPORTABLE
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

SRC_DIR = os.path.join(
    BASE_DIR,
    "src"
)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# ============================================================
# IMPORT YOUR RAG COMPONENTS
# ============================================================

from main import prepare_document
from embedder import Embedder
from retriever import Retriever
from rag import build_context, format_sources
from llm import LLM

from config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    TOP_K,
    SIMILARITY_THRESHOLD
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("📚 PDF RAG Assistant")

st.caption(
    "Ask questions about your PDF using "
)


# ============================================================
# SESSION STATE
# ============================================================

if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "embedder" not in st.session_state:
    st.session_state.embedder = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    st.divider()

    # --------------------------------------------------------
    # TOP K
    # --------------------------------------------------------

    top_k = st.slider(
        "Top-K chunks",
        min_value=1,
        max_value=10,
        value=TOP_K,
        help=(
            "Number of chunks retrieved "
            "from FAISS."
        )
    )

    # --------------------------------------------------------
    # THRESHOLD
    # --------------------------------------------------------

    threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(SIMILARITY_THRESHOLD),
        step=0.01,
        help=(
            "Minimum similarity score required "
            "for a chunk to be considered relevant."
        )
    )

    st.divider()

    # --------------------------------------------------------
    # PDF UPLOAD
    # --------------------------------------------------------

    st.header("📄 PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"]
    )

    # --------------------------------------------------------
    # BUILD INDEX
    # --------------------------------------------------------

    if uploaded_file:

        st.success(
            f"Selected: {uploaded_file.name}"
        )

        if st.button(
            "🔨 Process PDF",
            use_container_width=True
        ):

            os.makedirs(
                os.path.join(
                    BASE_DIR,
                    "data"
                ),
                exist_ok=True
            )

            pdf_path = os.path.join(
                BASE_DIR,
                "data",
                uploaded_file.name
            )

            # Save uploaded PDF
            with open(
                pdf_path,
                "wb"
            ) as file:

                file.write(
                    uploaded_file.getbuffer()
                )

            # ------------------------------------------------
            # PROCESS
            # ------------------------------------------------

            with st.spinner(
                "Processing PDF..."
            ):

                try:

                    (
                        index,
                        chunks,
                        embedder
                    ) = prepare_document(
                        pdf_path
                    )

                    st.session_state.index = index

                    st.session_state.chunks = chunks

                    st.session_state.embedder = embedder

                    st.session_state.llm = LLM()

                    st.session_state.pdf_name = (
                        uploaded_file.name
                    )

                    st.session_state.messages = []

                    st.success(
                        "PDF processed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Error processing PDF:\n{e}"
                    )


# ============================================================
# CHECK WHETHER DOCUMENT IS READY
# ============================================================

if st.session_state.index is None:

    st.info(
        "👈 Upload a PDF and click "
        "**Process PDF** to get started."
    )

    st.stop()


# ============================================================
# DOCUMENT INFORMATION
# ============================================================

st.success(
    f"📄 Current document: "
    f"**{st.session_state.pdf_name}**"
)


# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# QUESTION INPUT
# ============================================================

question = st.chat_input(
    "Ask a question about your PDF"
)


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })


    # --------------------------------------------------------
    # ASSISTANT
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        # ====================================================
        # QUERY EMBEDDING
        # ====================================================

        with st.spinner(
            "Searching the PDF..."
        ):

            query_embedding = (
                st.session_state.embedder
                .encode_query(question)
            )


        # ====================================================
        # RETRIEVER
        # ====================================================

        retriever = Retriever(
            index=st.session_state.index,
            metadata=st.session_state.chunks,
            top_k=top_k,
            threshold=threshold
        )


        results = retriever.search(
            query_embedding
        )


        # ====================================================
        # NO RESULTS
        # ====================================================

        if not results:

            answer = (
                "I couldn't find relevant "
                "information in the PDF."
            )

            st.warning(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            st.stop()


        # ====================================================
        # RETRIEVED CHUNKS
        # ====================================================

        st.markdown(
            "### 🔍 Retrieved Chunks"
        )

        for result in results:

            page = result.get(
                "page",
                "Unknown"
            )

            chunk_id = result.get(
                "chunk_id",
                "Unknown"
            )

            score = result.get(
                "score",
                0
            )

            with st.expander(
                f"Page {page} | "
                f"Chunk {chunk_id} | "
                f"Score {score:.3f}"
            ):

                st.write(
                    result["text"]
                )


        # ====================================================
        # CONTEXT
        # ====================================================

        context = build_context(
            results
        )


        # ====================================================
        # GEMINI
        # ====================================================

        with st.spinner(
            "Generating answer..."
        ):

            try:

                answer = (
                    st.session_state.llm
                    .generate_answer(
                        question=question,
                        context=context
                    )
                )

            except Exception as e:

                st.error(
                    f"Gemini error:\n{e}"
                )

                st.stop()


        # ====================================================
        # ANSWER
        # ====================================================

        st.markdown(
            "### 🤖 Answer"
        )

        st.markdown(answer)


        # ====================================================
        # SOURCES
        # ====================================================

        st.markdown(
            "### 📚 Sources"
        )

        sources = format_sources(
            results
        )

        st.markdown(
            sources
        )


        # ====================================================
        # SAVE MESSAGE
        # ====================================================

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })