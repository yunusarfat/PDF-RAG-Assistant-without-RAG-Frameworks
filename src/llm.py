# src/llm.py

from google import genai

from config import (
    GEMINI_API_KEY,
    LLM_MODEL
)


class LLM:

    def __init__(self):

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )


    def generate_answer(
        self,
        question,
        context
    ):
        """
        Generate an answer using only
        the retrieved PDF context.
        """

        prompt = f"""
You are a helpful question-answering assistant.

Answer the user's question using ONLY the
provided context from the PDF.

Rules:

1. Do not use outside knowledge.
2. If the answer is not present in the context,
   say that the answer was not found in the PDF.
3. Keep the answer clear and concise.
4. Do not invent information.
5. Do not invent page numbers.
6. Use citation numbers such as [1], [2]
   when appropriate.

Context:

{context}

Question:

{question}

Answer:
"""

        response = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt
        )

        return response.text