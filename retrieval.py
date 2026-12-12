from langchain_qdrant import QdrantVectorStore
from pathlib import Path
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv

# load the env file
load_dotenv()


# vector embeddings
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embedding_model,
    path=str(Path(__file__).parent / "qdrant_db"),
    collection_name="gemini_embeddings",
)

# take the user query
user_query = input("Enter your query: ")

# similarity search
search_results = vector_db.similarity_search(
    query = user_query
)

relevant_context = "\n\n\n".join([f"Page Content: {result.page_content} \n Page Number: {result.metadata['page_label']} \n File Location: {result.metadata['source']}" for result in search_results])

SYSTEM_PROMPT = f"""
You are a helpful AI assistant who answers the user
query based on the available context retrieved from the
PDF file along with page content and page number.

You should only answer the user based on the following context
and navigate the user to open the right page number to 
know more about it.

Context: {relevant_context}
"""

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
response = llm.invoke([("system", SYSTEM_PROMPT), ("human", user_query)])
print(f"Result: {response.text}")