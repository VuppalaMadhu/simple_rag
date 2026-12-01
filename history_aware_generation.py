from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

persistence_directory = "db/chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory=persistence_directory, 
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"})

# query = "How do I subscribe to XSI events channel?"

# # retriever = db.as_retriever(search_kwargs={"k": 5})

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 3, 
#         "score_threshold": 0.3
#     }
# )

# relevant_docs = retriever.invoke(query)

# print(f"User Query: {query}")
# # Display results
# print("-------- Context --------")
# for i, doc in enumerate(relevant_docs, start=1):
#     print(f"{i}. {doc.page_content}\n")

model = ChatOpenAI(model="gpt-4o")

chat_history = []

def ask_question(user_query):
    """
    Ask a question to the model based on the provided query and relevant documents.

    Args:
        query (str): The user's question.

    Returns:
        str: The model's response.
    """
    if chat_history:
        # If there is chat history, include it in the messages
        messages = [
            SystemMessage(content="Given the chat history, rewrite the question to be more specific and answerable based on the context of the previous conversation.")            
        ] + chat_history + [    
            HumanMessage(content=f"New question: {user_query}")
        ]
        result = model.invoke(messages)
        search_question = result.content.strip()
    else:
       search_question = user_query

    retriever = db.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(search_question)

    for i, doc in enumerate(relevant_docs, start=1):
        print(f"{i}. {doc.page_content}\n")

    combined_input = f"""Based on following documents, please answer this question: {user_query}

    Documents:
    {chr(10).join(f"- {doc.page_content}" for doc in relevant_docs)}

    Please provide a concise and accurate answer based on the information from the documents. If the documents do not contain relevant information, please respond with "I don't know."
    """
    messages = [
        SystemMessage(content="You are a helpful assistant that provides accurate and concise answers based on the provided documents.")            
    ] + chat_history + [    
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.content
    chat_history.append(HumanMessage(content=user_query))
    chat_history.append(AIMessage(content=answer))
    
    return result


def start_chat():
    """
    Start the chat loop, allowing the user to ask questions and receive answers.

    The loop continues until the user types 'exit'.
    """
    print("Welcome to the document-based Q&A system! Type 'exit' to quit.")
    while True:
        user_query = input("Please enter your question: ")
        if user_query.lower() == "exit":
            print("Exiting the chat. Goodbye!")
            break
        response = ask_question(user_query)
        print(f"Answer: {response.content}\n")

if __name__ == "__main__":
    start_chat()


# result = model.invoke(messages)

# print(f"Answer: {result.content}")