from typing import TypedDict

from langgraph.graph import StateGraph
from langgraph.graph import START, END

from config import retriever
from config import llm


# ==========================
# STATE
# ==========================

class GraphState(TypedDict):
    question: str
    documents: list
    answer: str


# ==========================
# RETRIEVE NODE
# ==========================

def retrieve_node(state):

    print("\nRetrieving Documents...")

    docs = retriever.invoke(
        state["question"]
    )

    return {
        "documents": docs
    }


# ==========================
# GENERATE NODE
# ==========================

def generate_node(state):

    print("\nGenerating Answer...")

    context = "\n\n".join(
        [
            doc.page_content
            for doc in state["documents"]
        ]
    )

    prompt = f"""
You are an AI Career Mentor.

Answer ONLY from the provided context.

If the answer is not available,
say:

'I could not find this information in the uploaded documents.'

Context:
{context}

Question:
{state["question"]}
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# ==========================
# BUILD GRAPH
# ==========================

graph = StateGraph(GraphState)

graph.add_node(
    "retrieve",
    retrieve_node
)

graph.add_node(
    "generate",
    generate_node
)

graph.add_edge(
    START,
    "retrieve"
)

graph.add_edge(
    "retrieve",
    "generate"
)

graph.add_edge(
    "generate",
    END
)

app = graph.compile()


# ==========================
# CHAT LOOP
# ==========================

while True:

    question = input(
        "\nAsk Question (type exit): "
    )

    if question.lower() == "exit":
        break

    result = app.invoke(
        {
            "question": question
        }
    )

    print("\nAnswer:")
    print(result["answer"])