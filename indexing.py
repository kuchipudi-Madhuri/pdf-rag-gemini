from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from pathlib import Path

# load the env file
load_dotenv()



# step 1: loading the legal file => "Transformerss"
pdf_path = Path(__file__).parent/"Transformerss.pdf"
loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

# step 2: chunking = split the doc into multiple chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 300 # context understanding
)
split_docs = text_splitter.split_documents(documents=docs)

# step 3: convert the textual data into vector embeddings
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_db = QdrantVectorStore.from_documents(
    documents=split_docs,
    embedding=embedding_model,
    path=str(Path(__file__).parent / "qdrant_db"),
    collection_name="gemini_embeddings",
    force_recreate=True,
)

print("Indexing of the documents done!!!")