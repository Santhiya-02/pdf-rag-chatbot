import warnings
warnings.filterwarnings("ignore")

from src.config import (
    PDF_PATH,
    SENTENCES_PER_CHUNK,
    OVERLAP_SENTENCES,
)
from src.extract_text import extract_text_from_pdf
from src.chunk_text import chunk_pages
from src.embed_store import store_chunks


def ingest_pdf() -> None:
    """
    Process the PDF and store its chunks in ChromaDB.
    """

    print("=" * 60)
    print("PDF INGESTION PIPELINE")
    print("=" * 60)

    print(f"\n1. Reading PDF: {PDF_PATH}")
    pages = extract_text_from_pdf(PDF_PATH)
    print(f"   Extracted pages: {len(pages)}")

    empty_pages = [p["page"] for p in pages if not p["text"].strip()]
    if empty_pages:
        print(f"   Warning: {len(empty_pages)} empty/image-only pages skipped: {empty_pages}")

    pages = [p for p in pages if p["text"].strip()]

    if not pages:
        raise RuntimeError(
            "No extractable text found in the PDF. "
            "The file may be a scanned image-only PDF."
        )

    print("\n2. Splitting pages into chunks...")
    chunks = chunk_pages(
        pages=pages,
        sentences_per_chunk=SENTENCES_PER_CHUNK,
        overlap_sentences=OVERLAP_SENTENCES,
    )
    print(f"   Created chunks: {len(chunks)}")

    print("\n3. Creating embeddings and storing chunks...")
    stored_count = store_chunks(
        chunks=chunks,
        reset_collection=True,
    )
    print(f"   Stored chunks: {stored_count}")

    print("\nPDF ingestion completed successfully.")
    print("You can now run: python app.py")


if __name__ == "__main__":
    try:
        ingest_pdf()
    except Exception as error:
        print(f"\nIngestion failed:\n{error}")