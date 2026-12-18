
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Step 1: Extract text from PDF

def extract_text(pdf_file):

    document = pymupdf.open(
    stream=pdf_file.read(),
    filetype="pdf"

    )

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text()

        if text.strip():

            pages.append({
                "text": text,
                "page": page_number + 1
            })

    document.close()

    return pages


# Step 2: Split text into chunks

def create_chunks(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for page in pages:

        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:

            chunks.append({
                "text": chunk,
                "page": page["page"]
            })

    return chunks
