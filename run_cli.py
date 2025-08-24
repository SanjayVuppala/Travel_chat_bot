# run_cli.py

from RAG_Data.rag_chain import qa_chain

def main():
    print("✈️ Travel AI Assistant CLI 🏖️🌴🧳")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye! Have a great trip! ✈️")
            break

        # Get answer from RAG chain
        result = qa_chain({"query": user_input})
        answer = result['result']
        print(f"Assistant: {answer}\n")

        # Optionally, show source documents
        if 'source_documents' in result and result['source_documents']:
            print("Relevant Places:")
            for doc in result['source_documents']:
                meta = doc.metadata
                print(
                    f"- Place: {meta.get('place', '')} | "
                    f"City: {meta.get('city', '')} | "
                    f"Rating: {meta.get('rating', '')} | "
                    f"Distance: {meta.get('distance', '')} km"
                )
            print("\n")

if __name__ == "__main__":
    main()
