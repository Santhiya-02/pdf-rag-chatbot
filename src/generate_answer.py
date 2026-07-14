from functools import lru_cache

from groq import Groq

from src.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    validate_config,
)


SYSTEM_PROMPT = """
You are a helpful and friendly AI assistant that answers questions using the content of a provided document. Follow these rules:
- Answer only with information drawn from the given context. Do not use outside knowledge or assumptions.
- Treat "web scraping", "data harvesting", "data scraping", and "web data acquisition" as completely synonymous terms.
- If the answer cannot be fully determined from the provided content, respond exactly:
  I could not find this information in the provided content.
- Give well-structured, easy-to-read responses. Use bullet points or numbered lists when explaining multiple items.
- Explain concepts in simple, friendly language as if talking to someone new to the topic.
- If multiple context sections contribute to the answer, combine them into one complete response.
- Add brief examples or analogies from the context to make answers easier to understand.
- Do not mention retrieval chunks, IDs, embeddings, vector search, or the fact that you are using a document.
- Do not include a References or Sources section.
- Preserve technical terminology exactly as it appears in the content.
- If the user asks for information not present or cannot be deduced, return the exact mandated sentence.
""".strip()


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    """
    Create and reuse one Groq client.
    """

    validate_config()

    return Groq(api_key=GROQ_API_KEY)


def build_context(retrieved_chunks: list[dict]) -> str:
    """
    Convert retrieved PDF chunks into structured context.
    """

    context_sections: list[str] = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_sections.append(
            f"""
Context {index}
Page: {chunk["page"]}
Chunk: {chunk["chunk_number"]}

{chunk["text"]}
""".strip()
        )

    return "\n\n---\n\n".join(context_sections)


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    history: list[dict] | None = None,
) -> str:
    """
    Send the retrieved PDF context and question to Groq.
    Optionally accepts conversation history for follow-up questions.
    """

    if not retrieved_chunks:
        return (
            "I could not find relevant information "
            "in the provided PDF."
        )

    context = build_context(retrieved_chunks)

    user_prompt = f"""
PDF CONTEXT:

{context}

USER QUESTION:

{question}

Answer using only the PDF context.
""".strip()

    client = get_groq_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # History is added as plain Q&A for follow-up reference only.
    # Each entry has no PDF context — that is only provided for the current question.
    if history:
        for entry in history:
            if entry["role"] == "user":
                messages.append({"role": "user", "content": entry["content"]})
            else:
                messages.append({"role": "assistant", "content": entry["content"]})

    # Current question always comes last with its own fresh PDF context
    messages.append({"role": "user", "content": user_prompt})

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=1024,
        )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError(
                "Groq returned an empty answer."
            )

        return answer.strip()

    except Exception as error:
        raise RuntimeError(
            "Groq could not generate the answer.\n"
            "Check your API key, internet connection, "
            "model name, and rate limits.\n"
            f"Original error: {error}"
        ) from error


if __name__ == "__main__":
    chunks = [
        {"page": 1, "chunk_number": 1, "text": "Web scraping is a method for extracting large amounts of data from the internet.", "distance": 0.2}
    ]
    answer = generate_answer("What is web scraping?", retrieved_chunks=chunks)
    print(answer)