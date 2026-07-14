import chromadb

from src.config import CHROMA_PATH, COLLECTION_NAME
from src.embedding_model import create_embeddings


def get_chroma_client() -> chromadb.PersistentClient:
    """
    Create a Chroma client that saves data to disk.
    """

    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_or_create_collection():
    """
    Get an existing collection or create it.
    """

    client = get_chroma_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def recreate_collection():
    """
    Delete the existing collection and create an empty one.

    Useful when the PDF or chunking settings change.
    """

    client = get_chroma_client()

    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"Deleted old collection: {COLLECTION_NAME}")
    except Exception as e:
        if "does not exist" not in str(e).lower():
            raise RuntimeError(f"Failed to delete collection: {e}") from e

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def store_chunks(
    chunks: list[dict],
    reset_collection: bool = True,
) -> int:
    """
    Create embeddings and store all chunks in ChromaDB.
    """

    if not chunks:
        raise ValueError("No chunks were provided for storage.")

    if reset_collection:
        collection = recreate_collection()
    else:
        collection = get_or_create_collection()

    documents = [chunk["text"] for chunk in chunks]

    metadatas = [
        {
            "page": chunk["page"],
            "chunk_number": chunk["chunk_number"],
        }
        for chunk in chunks
    ]

    ids = [chunk["id"] for chunk in chunks]

    print("Creating embeddings for PDF chunks...")
    embeddings = create_embeddings(documents)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return len(chunks)


def get_collection_count() -> int:
    """
    Return the number of stored chunks.
    """

    collection = get_or_create_collection()
    return collection.count()


if __name__ == "__main__":
    count = get_collection_count()
    print(f"Chunks stored in ChromaDB: {count}")