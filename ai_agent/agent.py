from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from ai_agent.tools import general_question_tool, mil_std_rag_tool

load_dotenv()

# Gemini 3 function-calling, mevcut LangGraph sürümünde thought_signature
# bilgisini koruyamadığı için burada güvenli bir metin tabanlı router kullanılır.
router_model = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0,
)

router_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Kullanıcı sorusunu sınıflandır. "
        "Soru RKT-MIL-STD-001 eğitim dokümanı, elektronik kontrol birimi, "
        "çalışma/depolama sıcaklığı, nem, titreşim, mekanik şok, rakım, güç "
        "gereksinimleri veya test kabul kriterleri hakkındaysa yalnızca "
        "mil_std_rag_tool yaz. Diğer bütün sorularda yalnızca "
        "general_question_tool yaz. Açıklama ekleme.",
    ),
    ("human", "{question}"),
])

router_chain = router_prompt | router_model | StrOutputParser()


def select_tool(question: str) -> str:
    """Soruyu Gemini ile sınıflandırıp kullanılacak tool adını döndürür."""
    decision = router_chain.invoke({"question": question}).strip().lower()
    if "mil_std_rag_tool" in decision:
        return "mil_std_rag_tool"
    return "general_question_tool"


def main() -> None:
    """Terminalden soru alır, uygun tool'u çalıştırır ve cevabı yazdırır."""
    conversation_history = []

    while True:
        user_input = input("Kullanıcı: ").strip()

        if user_input.lower() in {"çıkış", "cikis", "exit", "quit"}:
            break
        if not user_input:
            print("Lütfen bir soru yaz.")
            continue

        selected_tool = select_tool(user_input)

        # Önceki kısa konuşma geçmişi, takip sorularının anlaşılmasına yardım eder.
        history_text = "\n".join(conversation_history[-6:])
        question_with_history = user_input
        if history_text:
            question_with_history = (
                f"Önceki konuşma:\n{history_text}\n\n"
                f"Güncel kullanıcı sorusu: {user_input}"
            )

        if selected_tool == "mil_std_rag_tool":
            response = mil_std_rag_tool.invoke({"question": question_with_history})
        else:
            response = general_question_tool.invoke({"question": question_with_history})

        print(f"Kullanılan tool: {selected_tool}")
        print(f"Agent: {response}")

        conversation_history.extend([
            f"Kullanıcı: {user_input}",
            f"Agent: {response}",
        ])


if __name__ == "__main__":
    main()
