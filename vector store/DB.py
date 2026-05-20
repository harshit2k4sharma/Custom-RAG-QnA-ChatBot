from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence,", metadata={"source":"AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python", metadata={"source":"DataScience_book"}),
    Document(page_content="Neural Networks are used for data manipulation in Python", metadata={"source":"DL_book"})
]

embedding_model = MistralAIEmbeddings()

vectorstore= Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory = "chroma-db"
)

#NOW Initializing the retirivers to retrieve the data from chroma-db
result = vectorstore.similarity_search("What is used for data analysis?",k=1)# k means no. of returns we want

for r in result:
    print(r.page_content)
    print(r.metadata)


retriever = vectorstore.as_retriever()

docs = retriever.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)
    