import re
from src.extract_text import extract_text_from_pdf


def _split_sentences(text: str) -> list[str]:
    """
    Split text into individual sentences with semantic awareness.
    Joins newlines within sentences, handles headers, colons, bullets, and abbreviations.
    """
    # Normalize spaces
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Split into lines to identify layouts
    lines = [line.strip() for line in text.split('\n')]
    
    sentences = []
    current_sentence = []
    
    # Common abbreviations to avoid incorrect splits
    abbreviations = {
        'eg', 'ie', 'vs', 'approx', 'etc', 'al', 'dr', 'mr', 'mrs', 
        'prof', 'inc', 'co', 'ltd', 'u.s', 'jan', 'feb', 'mar', 
        'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'
    }
    
    for i, line in enumerate(lines):
        if not line:
            if current_sentence:
                sentences.append(" ".join(current_sentence))
                current_sentence = []
            continue
            
        current_sentence.append(line)
        
        # Decide if the sentence should end at this line
        should_end = False
        
        # 1. Ends with sentence-ending punctuation (. ! ?)
        if re.search(r'[.!?]$', line):
            # Check if the last word is an abbreviation
            words = line.split()
            if words:
                last_word = words[-1].lower().rstrip('.!?')
                if last_word not in abbreviations:
                    should_end = True
        
        # 2. Ends with a colon (often introduces a list or new section)
        elif line.endswith(':'):
            should_end = True
            
        # 3. Next line starts with a list bullet or number pattern
        elif i + 1 < len(lines):
            next_line = lines[i+1]
            if next_line:
                # Matches list bullets like "-", "*", "•", "1.", "a."
                is_bullet = re.match(r'^([-*•]|\d+\.|\w\.)\s*', next_line)
                if is_bullet:
                    should_end = True
                # If current line is relatively short and next line starts with a capital letter (header heuristic)
                elif len(line) < 60 and re.match(r'^[A-Z]', next_line):
                    should_end = True
                    
        # 4. Last line of the page
        if i == len(lines) - 1:
            should_end = True
            
        if should_end:
            sentences.append(" ".join(current_sentence))
            current_sentence = []
            
    if current_sentence:
        sentences.append(" ".join(current_sentence))
        
    # Further clean up and split any compound sentences within the joined lines
    final_sentences = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        # Split on sentence endings (.!?) followed by space
        raw_splits = re.split(r'(?<=[.!?])\s+', s)
        temp_sentence = ""
        for part in raw_splits:
            if not part:
                continue
            if temp_sentence:
                # Check if temp_sentence ends with an abbreviation
                words = temp_sentence.strip().split()
                if words:
                    last_word = words[-1].lower().rstrip('.!?')
                    if last_word in abbreviations:
                        temp_sentence += " " + part
                        continue
                final_sentences.append(re.sub(r'\s+', ' ', temp_sentence).strip())
                temp_sentence = part
            else:
                temp_sentence = part
        if temp_sentence:
            final_sentences.append(re.sub(r'\s+', ' ', temp_sentence).strip())
            
    return [s for s in final_sentences if s]


def chunk_by_sentences(
    text: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[str]:
    """
    Group sentences into overlapping chunks.
    Each chunk contains `sentences_per_chunk` sentences.
    Consecutive chunks share `overlap_sentences` sentences for context continuity.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    start = 0

    while start < len(sentences):
        group = sentences[start: start + sentences_per_chunk]
        chunks.append(" ".join(group))
        start += step

    return chunks


def chunk_pages(
    pages: list[dict],
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[dict]:
    """
    Convert extracted pages into sentence-based chunks with metadata.
    """
    all_chunks: list[dict] = []

    for page_data in pages:
        page_number = page_data["page"]
        page_text = page_data["text"]

        page_chunks = chunk_by_sentences(
            text=page_text,
            sentences_per_chunk=sentences_per_chunk,
            overlap_sentences=overlap_sentences,
        )

        for chunk_number, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append(
                {
                    "id": f"page-{page_number}-chunk-{chunk_number}",
                    "text": chunk_text,
                    "page": page_number,
                    "chunk_number": chunk_number,
                }
            )

    return all_chunks


if __name__ == "__main__":
    from src.config import PDF_PATH
    pages = extract_text_from_pdf(PDF_PATH)
    chunks = chunk_pages(pages)
    print(f"Total chunks created: {len(chunks)}")
    if chunks:
        print("\nFirst chunk preview:")
        print(chunks[0]["text"])
