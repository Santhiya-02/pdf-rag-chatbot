import warnings
warnings.filterwarnings("ignore")

from src.config import TOP_K
from src.retrieve import retrieve_relevant_chunks
from src.generate_answer import generate_answer


def ask_pdf(
    question: str,
    top_k: int = TOP_K,
    history: list[dict] | None = None,
) -> dict:
    """
    Run the complete RAG query pipeline.

    Question
        -> retrieval
        -> context construction
        -> LLM answer
    """

    retrieved_chunks = retrieve_relevant_chunks(question, top_k=top_k)

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        history=history,
    )

    unique_pages = sorted(
        {
            chunk["page"]
            for chunk in retrieved_chunks
        }
    )

    return {
        "question": question,
        "answer": answer,
        "sources": unique_pages,
        "retrieved_chunks": retrieved_chunks,
    }

if __name__ == "__main__":
    response = ask_pdf("What is this document about?")
    print(response["answer"])