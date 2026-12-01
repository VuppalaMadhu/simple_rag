import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents_from_directory(directory_path):
    """
    Load documents from a specified directory using DirectoryLoader.

    Args:
        directory_path (str): The path to the directory containing documents.

    Returns:
        List[Document]: A list of loaded documents.
    """
    loader = DirectoryLoader(directory_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    if len(documents) == 0:
        raise ValueError(f"No documents found in the directory: {directory_path}")

    # for i, doc in enumerate(documents[:2]):
    #     print(f"\nDocument {i + 1}:")
    #     print(f"  Source: {doc.metadata.get('source', 'Unknown Source')}")
    #     print(f"  Content length: {len(doc.page_content)} characters")
    #     print(f"  Content Preview: {doc.page_content[:200]}...")  # Print first 200 characters
    #     print(f"  Metadata: {doc.metadata}")

    return documents

def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    """
    Split documents into smaller chunks using CharacterTextSplitter.

    Args:
        documents (List[Document]): A list of documents to be split.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The number of overlapping characters between chunks.

    Returns:
        List[Document]: A list of split documents.
    """
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_documents = text_splitter.split_documents(documents)

    # if split_documents:
    #     for i, doc in enumerate(split_documents[:5]):
    #         print(f"\nSplit Document {i + 1}:")
    #         print(f"  Content length: {len(doc.page_content)} characters")
    #         print(f"  Content Preview: {doc.page_content}...")
    #         print(f"  Metadata: {doc.metadata}")

    #     if len(split_documents) > 5:
    #         print(f"\nTotal split documents: {len(split_documents)}. Displaying first 5 only.")

    return split_documents


def create_embeddings_and_vector_store(split_documents, persist_directory="db/chroma_db"):
    """
    Create embeddings for the split documents and store them in a vector store.

    Args:
        split_documents (List[Document]): A list of split documents.

    Returns:
        Chroma: A Chroma vector store containing the document embeddings.
    """
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

    # Create a Chroma vector store from the split documents and embeddings
    print("Creating vector store from split documents...")
    vector_store = Chroma.from_documents(documents = split_documents, 
                                         embedding = embeddings_model,
                                         persist_directory = persist_directory,
                                         collection_metadata = {"hnsw:space": "cosine"})
    
    print(f"Vector store created with {vector_store._collection.count()} documents.")

    # Persist the vector store to disk
    print(f"Vector store saved to {persist_directory}.")

    return vector_store


def main():
    print("Starting the ingestion pipeline...")
    # Load documents from a directory    
    documents = load_documents_from_directory("BW_Docs")
    print("Documents loaded successfully.")

    # Split documents into smaller chunks
    chunks = split_documents(documents)
    print("Documents split into chunks successfully.")

    # # Create embeddings for the split documents
    vector_store = create_embeddings_and_vector_store(chunks)
    print("Vector store created successfully.")

if __name__ == "__main__":
    main()