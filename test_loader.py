
from document_loader import extract_text, create_chunks

# Read PDF
with open("sample.pdf", "rb") as pdf_file:
    
    pages = extract_text(pdf_file)

    print("PDF extraction successful!")
    print("Total pages:", len(pages))

    # Create chunks
    chunks = create_chunks(pages)

    print("Chunking successful!")
    print("Total chunks:", len(chunks))

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0]["text"])


