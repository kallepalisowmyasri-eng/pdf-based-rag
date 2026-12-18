

from document_loader import extract_text, create_chunks

from vector_store import (
    client,
    COLLECTION_NAME,
    create_collection,
    store_chunks
)


# Step 1: Load PDF
with open("sample.pdf", "rb") as pdf_file:
    pages = extract_text(pdf_file)

print("PDF loaded successfully!")
print("Total pages:", len(pages))


# Step 2: Create chunks
chunks = create_chunks(pages)

print("Total chunks:", len(chunks))

if not chunks:
    raise ValueError("No text found in PDF.")


# Step 3: Create a fresh Qdrant collection
if client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)
    print("Old collection deleted.")

create_collection()


# Step 4: Generate embeddings and store chunks
store_chunks(chunks)

print("PDF indexing completed successfully!")
