import sys
import io
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.embed_store import get_collection_count
from src.rag_pipeline import ask_pdf

DEBUG = False
LOGS_DIR = Path("logs")
HISTORY_DIR = Path("chat_history")
LOGS_DIR.mkdir(exist_ok=True)
HISTORY_DIR.mkdir(exist_ok=True)


def setup_logger(session_id: str) -> logging.Logger:
    log_file = LOGS_DIR / f"session_{session_id}.log"
    logger = logging.getLogger(session_id)
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def save_chat_history(session_id: str, history: list[dict]) -> None:
    path = HISTORY_DIR / f"session_{session_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"session_id": session_id, "turns": history}, f, indent=2, ensure_ascii=False)


def display_sources(retrieved_chunks: list[dict]) -> None:
    print("\nRetrieved evidence:")
    for index, chunk in enumerate(retrieved_chunks, start=1):
        preview = chunk["text"].replace("\n", " ")[:160]
        print(
            f"  {index}. Page {chunk['page']} | "
            f"Chunk {chunk['chunk_number']} | "
            f"Distance {chunk['distance']:.4f}"
        )
        print(f"     {preview}...")


def run_terminal_chatbot() -> None:
    # Initialize session before anything else so errors are always logged
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(session_id)
    chat_log: list[dict] = []

    print("=" * 60)
    print("PDF RAG CHATBOT")
    print("=" * 60)

    # Validate config immediately at startup
    try:
        from src.config import validate_config
        validate_config()
    except Exception as e:
        print(f"\nStartup error: {e}")
        logger.error("Startup config error: %s", e)
        return

    stored_chunks = get_collection_count()

    if stored_chunks == 0:
        print("\nVector database is empty. Running ingestion first...\n")
        logger.info("Vector database empty. Starting ingestion.")
        try:
            from ingest import ingest_pdf
            ingest_pdf()
            stored_chunks = get_collection_count()
        except Exception as e:
            print(f"\nIngestion failed: {e}")
            logger.error("Ingestion failed: %s", e)
            return

    print(f"\nLoaded {stored_chunks} stored PDF chunks.")
    print("Ask questions about the PDF.")
    print(f"Session ID: {session_id}")
    print("Type 'exit' or 'quit' to stop.\n")
    logger.info("Session started. Chunks loaded: %d", stored_chunks)

    history: list[dict] = []

    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            print("\nInput stream closed. Chatbot stopped.")
            logger.info("Session ended via EOF.")
            break

        if not question:
            print("Please enter a question.\n")
            continue

        if question.lower() in {"exit", "quit"}:
            print("\nChatbot stopped.")
            logger.info("Session ended by user.")
            break

        if len(question) > 500:
            print("Question is too long. Please keep it under 500 characters.\n")
            continue

        logger.info("USER: %s", question)

        try:
            result = ask_pdf(question, history=history)

            print("\nAssistant:")
            print(result["answer"])

            if DEBUG:
                display_sources(result["retrieved_chunks"])

            logger.info("ASSISTANT: %s", result["answer"])
            logger.info("SOURCES: pages %s", result["sources"])

            history.append({"role": "user", "content": question})  # plain question only, no chunk context
            history.append({"role": "assistant", "content": result["answer"]})
            history = history[-10:]

            chat_log.append({
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
            })
            save_chat_history(session_id, chat_log)

            print("\n" + "-" * 60 + "\n")

        except Exception as error:
            err_str = str(error).lower()
            logger.error("ERROR: %s", error)
            if "rate limit" in err_str or "429" in err_str:
                print("\nGroq rate limit hit. Please wait a moment before asking again.\n")
            elif "api key" in err_str or "401" in err_str:
                print("\nInvalid or missing GROQ_API_KEY. Check your .env file.\n")
            elif "connection" in err_str or "timeout" in err_str:
                print("\nNetwork error. Check your internet connection.\n")
            else:
                print(f"\nError: {error}\n")


if __name__ == "__main__":
    run_terminal_chatbot()