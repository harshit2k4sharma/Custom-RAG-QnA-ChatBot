#load pdf
#split into chunks
#create the embeddings
#store into chroma-db

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

#loading the pdf
data = PyPDFLoader(r"document loaders\deeplearning.pdf")
docs = data.load()

#splitting the text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

#creating embeddings
embedding_model = MistralAIEmbeddings()

#creating and storing into chroma-db
vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding=embedding_model,
    persist_directory = "chroma-db"
)