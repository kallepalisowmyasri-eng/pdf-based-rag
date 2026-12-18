from llm_config import llm
from vector_store import retrieve_chunks
def check_context(question, context):

    prompt = f"""
    Is the following context useful for answering
    the question?

    Question: {question}

    Context:
    {context[:6000]}

    Reply only YES or NO.
    """

    response = llm.invoke(prompt)

    return "YES" in response.content.upper()


def check_answer(question, context, answer):

    prompt = f"""
    Check whether the answer is fully supported
    by the context.

    Question: {question}

    Context:
    {context[:6000]}

    Answer:
    {answer}

    Reply only YES or NO.
    """

    response = llm.invoke(prompt)

    return "YES" in response.content.upper()


def ask_self_rag(question):

    chunks = retrieve_chunks(question, top_k=4)

    if not chunks:
        return "No relevant information found."

    context = "\n\n".join(
        point.payload["text"]
        for point in chunks
        if point.payload
    )

    if not check_context(question, context):
        return "The retrieved context is not relevant to the question."

    prompt = f"""
    Answer the question using only the context.

    Context:
    {context}

    Question:
    {question}

    Do not add unsupported information.
    """

    response = llm.invoke(prompt)

    answer = response.content

    if check_answer(question, context, answer):
        return answer

    return "The generated answer could not be verified against the document."
