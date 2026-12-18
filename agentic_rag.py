
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector_store import retrieve_chunks

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


def rewrite_query(question):

    prompt = f"""
    Rewrite this question to improve document search.
    Keep the original meaning.

    Question: {question}
    """

    response = llm.invoke(prompt)

    return response.content.strip()


def ask_agentic_rag(question):

    print("Agent: Searching the document...")

    chunks = retrieve_chunks(question, top_k=4)

    if not chunks:

        print("Agent: Trying a rewritten question...")

        new_question = rewrite_query(question)

        chunks = retrieve_chunks(new_question, top_k=8)

    if not chunks:
        return "The document does not contain relevant information."

    context = "\n\n".join(
        point.payload["text"]
        for point in chunks
        if point.payload
    )

    prompt = f"""
    You are a document research assistant.

    Use only the following retrieved context.

    Context:
    {context}

    User question:
    {question}

    Give a clear and accurate answer.
    If the answer is unavailable, say so.
    """

    print("Agent: Generating the answer...")

    response = llm.invoke(prompt)

    return response.content
