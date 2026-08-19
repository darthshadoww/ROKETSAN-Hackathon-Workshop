# .env dosyasındaki GOOGLE_API_KEY gibi gizli ayarları yüklemek için kullanılır.
import os
from dotenv import load_dotenv

# Soru ve doküman parçalarını sayısal vektörlere (embedding) dönüştürür.
from langchain_google_genai import GoogleGenerativeAIEmbeddings, GoogleGenerativeAI
# Daha önce oluşturup diske kaydettiğimiz FAISS vektör veritabanını yükler.
from langchain_community.vectorstores import FAISS
# Gemini'ye verilecek sistem talimatını ve kullanıcı sorusunu hazırlar.
from langchain_core.prompts import ChatPromptTemplate
# Modelin döndürdüğü cevabı metin olarak almamızı sağlar.
from langchain_core.output_parsers import StrOutputParser

# .env dosyasını okuyarak API anahtarını ortam değişkenlerine ekler.
load_dotenv()

# Soru için embedding üretirken, veritabanını oluştururken kullanılan modelin aynısı kullanılmalıdır.
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# create_vector_db.py tarafından oluşturulan yerel FAISS indeksini belleğe yükler.
vector_store = FAISS.load_local("faiss_index", embeddings=embeddings, allow_dangerous_deserialization=True)

# Retriever, kullanıcının sorusuna en benzer doküman parçalarını getiren RAG bileşenidir.
# k=3: ilk üç ilgili parçayı getirir.
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Gemini, getirilen doküman parçalarına dayanarak nihai cevabı üretir.
model = GoogleGenerativeAI(model= "gemini-3.5-flash-lite", temperature=0.2, max_output_tokens=1024)

# Prompt, modele rolünü ve sadece verilen kaynak bilgisini kullanma kuralını verir.
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant who explains technical concepts. kullanicinin sorusunu sadece sana verilen context icerisindeki bilgileri kullanarak cevapla. Eger sorunun cevabi context icerisinde yoksa "Bu sorunun cevabi elimdeki dokumanlarda bulunmamaktadir." cevabini ver."""),
    ("human",
     """CONTEXT: {context}
QUESTION: {question}""")])

# Gemini'nin yanıt nesnesini düz metne çevirir.
output_parser = StrOutputParser()
# Zincir sırasıyla prompt'u hazırlar, Gemini'yi çağırır ve cevabı metne dönüştürür.
chain = prompt | model | output_parser

# Kullanıcının sorusu buraya yazılır.
if __name__ == "__main__":
    question = "Sistemin çalışabileceği sıcaklık aralığı nedir?"

    documents = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in documents)

    response = chain.invoke({
        "context": context,
        "question": question,
    })
    print("Response:", response)
