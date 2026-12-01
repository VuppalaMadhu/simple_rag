from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

persistence_directory = "db/chroma_db"

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistence_directory, 
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"})

query = "How do I subscribe to XSI events channel?"

# retriever = db.as_retriever(search_kwargs={"k": 5})

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 3, 
        "score_threshold": 0.3
    }
)

relevant_docs = retriever.invoke(query)

# print(f"User Query: {query}")
# # Display results
# print("-------- Context --------")
# for i, doc in enumerate(relevant_docs, start=1):
#     print(f"{i}. {doc.page_content}\n")

combined_input = f"""Based on following documents, please answer tis question: {query}

Documents:
{chr(10).join(f"- {doc.page_content}" for doc in relevant_docs)}

Please provide a concise and accurate answer based on the information from the documents. If the documents do not contain relevant information, please respond with "I don't know."
"""

model = ChatOpenAI(model="gpt-4o")

messages = [
    SystemMessage(content="You are a helpful assistant that provides accurate and concise answers based on the provided documents."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

print(f"Answer: {result.content}")