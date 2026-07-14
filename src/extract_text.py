import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str):
    """
    Extract text from PDF page by page.
    Returns a list of dictionaries:
    [
        {"page": 1, "text": "..."},
        {"page": 2, "text": "..."}
    ]
    """

    doc = fitz.open(pdf_path)
    pages = []

    _ligatures = str.maketrans({
        "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
        "\ufb03": "ffi", "\ufb04": "ffl", "\u2019": "'",
        "\u2018": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
    })

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text().translate(_ligatures)

        pages.append({
            "page": page_number,
            "text": text.strip()
        })

    doc.close()
    return pages

if __name__ == "__main__":
    from src.config import PDF_PATH
    pages = extract_text_from_pdf(PDF_PATH)

    print(f"Total pages extracted: {len(pages)}")
    print("\n--- Page 1 text preview ---\n")
    print(pages[0]["text"][:1000])