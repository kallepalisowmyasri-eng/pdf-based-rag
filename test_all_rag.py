

from vector_store import client, COLLECTION_NAME

from contextual_rag import ask_contextual_rag
from corrective_rag import ask_corrective_rag
from adaptive_rag import ask_adaptive_rag
from self_rag import ask_self_rag
from agentic_rag import ask_agentic_rag


# Step 1: Check Qdrant collection
if not client.collection_exists(COLLECTION_NAME):
    raise ValueError(
        "No indexed PDF found. Run python index_pdf.py first."
    )

print("Qdrant collection found!")
print("All RAG techniques are ready!")


# Step 2: Select RAG technique
rag_methods = {
    "1": ("Contextual RAG", ask_contextual_rag),
    "2": ("Corrective RAG", ask_corrective_rag),
    "3": ("Adaptive RAG", ask_adaptive_rag),
    "4": ("Self-RAG", ask_self_rag),
    "5": ("Agentic RAG", ask_agentic_rag)
}


# Step 3: Chatbot loop
while True:

    print("\n========== RAG CHATBOT ==========")
    print("1. Contextual RAG")
    print("2. Corrective RAG")
    print("3. Adaptive RAG")
    print("4. Self-RAG")
    print("5. Agentic RAG")
    print("0. Exit")

    choice = input("\nChoose RAG technique: ").strip()

    if choice == "0":
        print("Chatbot stopped.")
        break

    if choice not in rag_methods:
        print("Invalid choice. Try again.")
        continue

    name, rag_function = rag_methods[choice]

    print(f"\nSelected: {name}")

    question = input("Enter your question: ").strip()

    if not question:
        print("Please enter a question.")
        continue

    try:
        answer = rag_function(question)

        print("\n========== ANSWER ==========")
        print(answer)

    except Exception as error:
        print("\nError:", error)
