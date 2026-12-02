import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_pinecone import PineconeVectorStore
from langchain_anthropic import ChatAnthropic
from langchain_voyageai import VoyageAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
load_dotenv()
print("Initializing components")

embeddings = VoyageAIEmbeddings(model = "voyage-4")

llm = ChatAnthropic(model="claude-haiku-4-5",max_tokens = 2048)

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the context given:
    {context}

    Question : {question}
    Provide an answer: 

"""
)

def format_docs(docs):
    """Format retrieved docs into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL.
    Returns a chain that can be invoked with 
    {"question":"..."}
    """

    retrieval_chain = (
        RunnablePassthrough.assign(
            context = itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        |llm
        |StrOutputParser()
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving....")
    query = "What is a pinecone vector store?"
    result =  create_retrieval_chain_with_lcel().invoke({"question":query})
    print(result)
