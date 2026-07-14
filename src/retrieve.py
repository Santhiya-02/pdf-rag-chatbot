import warnings
warnings.filterwarnings("ignore")

from src.config import TOP_K, DISTANCE_THRESHOLD
from src.embed_store import get_or_create_collection
from src.embedding_model import create_embeddings


def expand_query(question: str) -> list[str]:
    """
    Generate alternative search queries to improve retrieval.
    """
    try:
        from src.generate_answer import get_groq_client
        from src.config import GROQ_MODEL

        client = get_groq_client()
        prompt = f"""
You are an expert search assistant. Given a user question, generate exactly 3 alternative search queries that are semantically similar but use different wording, synonyms, or technical terms relevant to web scraping and data extraction.
Return ONLY the 3 queries, one per line. Do not number them or add any other text.

User Question: {question}
""".strip()

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_completion_tokens=150,
        )

        queries = [q.strip() for q in response.choices[0].message.content.strip().split("\n") if q.strip()]
        # Return original query plus alternative queries, deduplicated
        return list(dict.fromkeys([question] + queries))
    except Exception as e:
        # Fallback to the original question if expansion fails
        return [question]


def retrieve_relevant_chunks(
    question: str,
    top_k: int = TOP_K,
    distance_threshold: float = DISTANCE_THRESHOLD,
) -> list[dict]:
    """
    Find chunks that are semantically similar to the question using Query Expansion.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    collection = get_or_create_collection()

    if collection.count() == 0:
        raise RuntimeError(
            "The vector database is empty. "
            "Run 'python ingest.py' first."
        )

    # 1. Expand query to handle mismatched terminology
    queries = expand_query(question)

    # 2. Generate embeddings for all queries at once
    query_embeddings = create_embeddings(queries)

    retrieved_chunks: list[dict] = []
    seen: set[str] = set()

    # 3. Query collection for each alternative embedding
    # Use a larger recall pool to capture relevant chunks that may rank slightly lower in individual lists
    recall_k = max(top_k * 2, 20)

    for q_embedding in query_embeddings:
        number_of_results = min(recall_k, collection.count())
        results = collection.query(
            query_embeddings=[q_embedding],
            n_results=number_of_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            if float(distance) <= distance_threshold:
                chunk_id = f"{metadata['page']}-{metadata['chunk_number']}"
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    retrieved_chunks.append(
                        {
                            "text": document,
                            "page": metadata["page"],
                            "chunk_number": metadata["chunk_number"],
                            "distance": float(distance),
                        }
                    )

    # Sort all merged chunks by distance to keep the best ones at the top
    retrieved_chunks.sort(key=lambda x: x["distance"])

    # Limit to top_k results overall
    return retrieved_chunks[:top_k]