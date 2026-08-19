# Bu dosya, bir AI agent'ın çağırabileceği iki ayrı aracı (tool) tanımlar.
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag.rag import retriever, chain as rag_chain
load_dotenv()

general_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
general_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Genel bilgi sorularını açık, doğru ve Türkçe cevaplayan yardımcı bir asistansın.",
    ),
    ("human", "{question}"),
])

general_chain = general_prompt | general_model | StrOutputParser()

@tool
def general_question_tool(question: str) -> str:
    """Genel bilgi, günlük yaşam, yemek, yazılım ve teknoloji sorularını cevaplar."""
    response = general_chain.invoke({"question": question})
    return response

@tool
def mil_std_rag_tool(question: str) -> str:
    """MIL-STD eğitim dokümanındaki konularla ilgili soruları cevaplar."""
    documents = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in documents])
    response = rag_chain.invoke({"context": context, "question": question})
    return response
