# # from dotenv import load_dotenv

# # from langchain_mistralai import ChatMistralAI
# # from langchain_community.document_loaders import TextLoader
# # from langchain_community.document_loaders import PyPDFLoader

# # from langchain_core.prompts import ChatPromptTemplate

# # load_dotenv()

# # data = PyPDFLoader(r"D:\Code\GEN-AI- Sheriyans\Part-2(RAG)\document loaders\GRU.pdf")
# # docs = data.load()

# # template = ChatPromptTemplate.from_messages([
# #     ("system", "your are an AI that summarizes the text"),
# #     ("human", "{data}")
# # ])

# # model = ChatMistralAI(
# #     model = "mistral-small-2506"
# # )

# # prompt = template.format_messages(data = docs)

# # result = model.invoke(prompt)
# # print(result.content)


# ### NOTE: we cannot use large files directly so we use chunking and store the chunks embeddings in vector DB

# from dotenv import load_dotenv

# from langchain_mistralai import ChatMistralAI
# from langchain_community.document_loaders import TextLoader
# from langchain_community.document_loaders import PyPDFLoader

# from langchain_core.prompts import ChatPromptTemplate
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# load_dotenv()

# data = PyPDFLoader(r"document loaders\deeplearning.pdf")
# docs = data.load()

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size = 1000,
#     chunk_overlap=200
# )

# chunks = splitter.split_documents(docs)

# template = ChatPromptTemplate.from_messages([
#     ("system", "your are an AI that summarizes the text"),
#     ("human", "{data}")
# ])

# model = ChatMistralAI(
#     model = "mistral-small-2506"
# )

# prompt = template.format_messages(data = docs)

# result = model.invoke(prompt)
# print(result.content)

#NOTE: we dont have to create the DB again and again so now we will only use the model over here to get the results from the DB


from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

#creating embedding of query and documents
embedding_model = MistralAIEmbeddings()

#storing in vector DB
vectorstore = Chroma(
    persist_directory= "chroma-db",
    embedding_function=embedding_model
)

#retrieving the data from vector DB
retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10, #initially 10 fir usmein MMR use karke 4 aayenge alagse
        "lambda_mult" :0.5 ##0 means highly diverse results and 1 means highly relevant results
    }
)

#initializing the LLM to generate answer from the retrieved data
llm = ChatMistralAI(model = "mistral-small-2506")

#prompt template 
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query)
    print(f"Retrieved {len(docs)} documents")

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    try:
        response = llm.invoke(final_prompt)
        print(f"\n AI: {response.content}")
    except Exception as e:
        print(f"\n Error calling LLM: {e}")
    