# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import TokenTextSplitter

# data = PyPDFLoader(r"document loaders/GRU.pdf")

# docs = data.load()

# splitter = TokenTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=10
# )

# chunks = splitter.split_documents(docs)

# print(len(chunks))

# print(chunks[0].page_content)


#THis is the thirsd type of text splitter which is RecursiveCharacterTextSplitter
# in this it splits the text first /n/n then if the chunk is too big it splits by /n then if it is still too big it splits by space and so on
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader("document loaders/GRU.pdf")

docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=10
)

chunks = splitter.split_documents(docs)

print(chunks[0].page_content)