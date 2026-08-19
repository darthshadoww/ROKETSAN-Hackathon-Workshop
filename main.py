import os

from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
#  Load environment variables from .env file
load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY is not set in the environment variables.")

model = ChatGoogleGenerativeAI(
    model= "gemini-3.5-flash-lite",
)



prompt = ChatPromptTemplate([
    ("system", "You are a assistant who explain technical concepts."),
    ("human",
     """ Konu : {topic}"""),
])
messages= prompt.format_messages(topic="What is the capital of France?")

#soruyu gonder
response = model.invoke(messages)

#cevabi yazdir
print(response.content)