
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector_store import retrieve_chunks

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


def check_relevance(question, chunks):

    if not chunks:
        return []

    context = "\n".join(
        point.payload["text"]
        for point in chunks
        if point.payload
    )

    prompt = f"""
    Check whether the context is relevant to the question.

    Question: {question}

    Context:
    {context[:6000]}

    Reply with only YES or NO.
    """

    response = llm.invoke(prompt)

    if "YES" in response.content.upper():
        return chunks

    return []


def rewrite_question(question):

    prompt = f"""
    Rewrite this question to improve document retrieval.
    Keep the original meaning.

    Question: {question}
    """

    response = llm.invoke(prompt)

    return response.content.strip()


def ask_corrective_rag(question):

    chunks = retrieve_chunks(question, top_k=4)

    relevant_chunks = check_relevance(question, chunks)

    if not relevant_chunks:

        print("Relevant context not found. Rewriting question...")

        new_question = rewrite_question(question)

        chunks = retrieve_chunks(new_question, top_k=8)

        relevant_chunks = check_relevance(new_question, chunks)

    if not relevant_chunks:
        return "The answer was not found in the document."

    context = "\n\n".join(
        point.payload["text"]
        for point in relevant_chunks
        if point.payload
    )

    prompt = f"""
    Answer using only the provided context.

    Context:
    {context}

    Question:
    {question}

    If the answer is missing, say so.
    """

    response = llm.invoke(prompt)

    return response.content
