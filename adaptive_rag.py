
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector_store import retrieve_chunks

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


def choose_strategy(question):

    if len(question.split()) <= 5:
        return "simple"

    return "complex"


def ask_adaptive_rag(question):

    strategy = choose_strategy(question)

    print("Selected strategy:", strategy)

    if strategy == "simple":

        chunks = retrieve_chunks(question, top_k=3)

    else:

        chunks = retrieve_chunks(question, top_k=7)

    if not chunks:
        return "No relevant information found in the document."

    context = "\n\n".join(
        point.payload["text"]
        for point in chunks
        if point.payload
    )

    prompt = f"""
    Answer the question using only the context.

    Context:
    {context}

    Question:
    {question}

    Give a clear and simple answer.
    If the answer is unavailable, say so.
    """

    response = llm.invoke(prompt)

    return response.content
