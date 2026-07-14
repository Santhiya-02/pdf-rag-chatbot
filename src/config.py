import os

from dotenv import load_dotenv

load_dotenv()


PDF_PATH = os.getenv("PDF_PATH", "C:/Users/Administrator/OneDrive/GoML_Internship/projects/rag_Scraper/data/scraper.pdf")

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "scraper_pdf")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.1-8b-instant",
)

SENTENCES_PER_CHUNK = int(os.getenv("SENTENCES_PER_CHUNK", "5"))
OVERLAP_SENTENCES = int(os.getenv("OVERLAP_SENTENCES", "1"))
TOP_K = int(os.getenv("TOP_K", "5"))
DISTANCE_THRESHOLD = float(os.getenv("DISTANCE_THRESHOLD", "0.8"))


def validate_config() -> None:
    """
    Check whether required configuration values exist.
    """

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. "
            "Add it to your .env file."
        )

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(
            f"PDF not found at: {PDF_PATH}. "
            "Check PDF_PATH in your .env file."
        )


if __name__ == "__main__":
    try:
        validate_config()
        print("Config OK")
        print(f"  PDF_PATH        : {PDF_PATH}")
        print(f"  CHROMA_PATH     : {CHROMA_PATH}")
        print(f"  COLLECTION_NAME : {COLLECTION_NAME}")
        print(f"  EMBEDDING_MODEL : {EMBEDDING_MODEL}")
        print(f"  GROQ_MODEL      : {GROQ_MODEL}")
        print(f"  TOP_K           : {TOP_K}")
        print(f"  DISTANCE_THRESHOLD: {DISTANCE_THRESHOLD}")
    except Exception as e:
        print(f"Config error: {e}")