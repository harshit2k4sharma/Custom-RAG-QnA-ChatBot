from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(chunk_size=10, chunk_overlap=1)


data = TextLoader(r"D:\Code\GEN-AI- Sheriyans\Part-2(RAG)\document loaders\notes.txt")

docs = data.load()
# print(docs[0])

chunks = splitter.split_documents(docs)
print(chunks)
print(len(chunks))