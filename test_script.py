from src.rag_assignment.agent import chat_with_agent
from src.rag_assignment.config import RETURNS_FILE

TEST_QUERIES = [
    ("test_1", "What is the return policy for electronics?"),
    ("test_2", "Where is my order ORD1002?"),
    ("test_3", "I want to return ORD1001, the earbuds don't fit well."),
    ("test_4", "Please return my order ORD1003."),
    ("test_5", "Can I return ORD1004?"),
    ("test_6", "Return ORD1005 please."),
    ("test_7", "Is water damage covered under warranty for my smartwatch ORD1003?"),
    ("test_8", "I want to return my order."),
    ("test_9", "Where is ORD9999?"),
    ("test_10", "Who won the cricket match yesterday?"),
]

def main():
    if RETURNS_FILE.exists():
        RETURNS_FILE.unlink()

    lines = []
    for session_id, query in TEST_QUERIES:
        res = chat_with_agent(session_id, query)
        block = (
            f"=== {session_id} ===\n"
            f"User: {query}\n"
            f"Assistant: {res['response']}\n"
            f"Tools Used: {res['tools_used']}\n"
            f"Documents Used: {res['documents_used']}\n"
        )
        print(block)
        lines.append(block)

    # Multi-turn memory demo on same session
    r1 = chat_with_agent("memory_demo", "I want to return my order.")
    r2 = chat_with_agent("memory_demo", "It is ORD1004 and it is too small.")
    block = (
        "=== Extra Multi-Turn Memory Test ===\n"
        f"User Turn 1: I want to return my order.\n"
        f"Assistant Turn 1: {r1['response']}\n"
        f"User Turn 2: It is ORD1004 and it is too small.\n"
        f"Assistant Turn 2: {r2['response']}\n"
        f"Tools Used Turn 2: {r2['tools_used']}\n"
    )
    print(block)
    lines.append(block)

    with open("test_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSaved output to test_output.txt")

if __name__ == "__main__":
    main()