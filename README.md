# Gemini LLM Workshop

Bu proje Gemini, LangChain, FAISS tabanlı RAG ve tool yönlendirme örneklerini içerir.

## Kurulum

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Proje kökünde bir `.env` dosyası oluşturup API anahtarını ekleyin:

```text
GOOGLE_API_KEY=your_api_key_here
```

`.env` dosyası Git tarafından takip edilmez. Gerçek API anahtarlarını kaynak koduna veya dokümantasyona eklemeyin.

## Çalıştırma

Vektör indeksini oluşturun:

```bash
python rag/create_vector_db.py
```

Agent'ı başlatın:

```bash
python -m ai_agent.agent
```

Agent genel soruları `general_question_tool`, RKT-MIL-STD-001 dokümanı hakkındaki soruları `mil_std_rag_tool` üzerinden yanıtlar.
