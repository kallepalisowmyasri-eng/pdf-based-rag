

from llm_config import llm
from vector_store import (
    retrieve_chunks,
    create_collection,
    store_chunks
)


# Step 1: Generate document summary
def generate_document_summary(chunks):

    document_text = "\n".join(
        chunk["text"] for chunk in chunks
    )

    prompt = f"""
    Summarize this document.
    Include its main topic and important sections.

    Document:
    {document_text[:12000]}
    """

    response = llm.invoke(prompt)

    return response.content


# Step 2: Add context to each chunk
def add_context_to_chunks(chunks):

    summary = generate_document_summary(chunks)

    contextual_chunks = []

    for chunk in chunks:

        prompt = f"""
        Document summary:
        {summary}

        Current text chunk:
        {chunk["text"]}

        Write a short explanation of how this chunk
        relates to the overall document.

        Keep the original meaning.
        Do not invent information.
        """

        response = llm.invoke(prompt)

        contextual_text = (
            response.content.strip()
            + "\n\n"
            + chunk["text"]
        )

        contextual_chunks.append({
            "text": contextual_text,
            "page": chunk["page"]
        })

    return contextual_chunks


# Step 3: Store contextual chunks
def index_contextual_documents(chunks):

    contextual_chunks = add_context_to_chunks(chunks)

    create_collection()

    store_chunks(contextual_chunks)

    print("Contextual RAG indexing completed!")


# Step 4: Retrieve relevant chunks
def ask_contextual_rag(question):

    results = retrieve_chunks(question)

    context = "\n\n".join(
        point.payload["text"]
        for point in results
        if point.payload and "text" in point.payload
    )

    if not context:
        return "No relevant information found in the document."

    prompt = f"""
    Answer the question using only the given context.

    Context:
    {context}

    Question:
    {question}

    If the answer is not available in the context,
    say that it is not available in the document.
    """

    response = llm.invoke(prompt)

    return response.content
