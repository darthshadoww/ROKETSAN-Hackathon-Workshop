1- Chunking ve embedding'e dikkat et. onemli

 ![alt text](image.png)

 2- retrieval'de cosin similarity kullaniyormus hoca. 0-1 arasai deger atar, threshold da genelde 0.8 olur.

## RAG, embedding ve FAISS notları

### Ana fikir

RAG (Retrieval-Augmented Generation), modele cevap üretmeden önce kendi dokümanlarımızda arama yaptırma yaklaşımıdır. LLM bütün dokümanı her seferinde okumaz; sadece soruyla ilgili bölümler Gemini'ye `context` olarak verilir.

```text
Teknik doküman
  → chunking (küçük parçalara ayırma)
  → embedding (her parçayı anlam vektörüne çevirme)
  → FAISS'e kaydetme

Kullanıcı sorusu
  → sorunun embedding'i
  → FAISS'te en benzer chunk'ları bulma
  → bulunan chunk'ları Gemini'ye context olarak verme
  → Gemini'nin cevabı üretmesi
```

### Vektörel depolama ne demek?

Evet: veri setindeki her doküman parçası için bir embedding vektörü oluşturulur ve FAISS bu vektörleri aramak için indeksler. Örneğin bir metin parçası, `[0.12, -0.48, 0.77, ...]` gibi uzun bir sayı listesine dönüştürülür. Sayılar tek tek kelimeleri değil, metnin anlamsal temsilini ifade eder.

Soru da aynı embedding modeliyle vektöre çevrilir. FAISS, soru vektörünü kayıtlı chunk vektörleriyle (ör. cosine similarity kullanarak) karşılaştırır ve anlam bakımından en yakın sonuçları getirir.

### `create_vector_db.py` adımları

- `Document(...)`: Ham metni LangChain'in kullanacağı belge nesnesine dönüştürür.
- `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)`: Uzun dokümanı parçalara ayırır. Overlap, bir cümle iki parçaya bölünürse bağlamın korunmasına yardımcı olur.
- `GoogleGenerativeAIEmbeddings(...)`: Her chunk için Gemini embedding modeliyle vektör üretir.
- `FAISS.from_documents(...)`: Metin, metadata ve embedding bilgilerini FAISS indeksine ekler.
- `save_local("faiss_index")`: İndeksi diske kaydeder; uygulama yeniden açıldığında embedding'leri tekrar üretmeye gerek kalmaz.

### `rag.py` retrieval adımı

`retriever.invoke(question)`, soruyu embedding'e çevirir ve FAISS'ten en ilgili chunk'ları getirir. Ardından bu parçalar bir `context` metninde birleştirilerek generative Gemini modeline gönderilir.

### Neden FAISS kullanılır?

Tüm dokümanı her soru için LLM'e göndermek yavaş, pahalı ve büyük dokümanlarda bağlam penceresi nedeniyle sınırlıdır. FAISS yalnızca ilgili parçaları getirir. Embedding modeli aramayı yapar; generative model ise getirilen bilgiye dayanarak doğal dilde cevap üretir.

## AI agent ve tools notları

Bir **tool**, AI agent'ın belirli bir işi yapması için tanımlanmış fonksiyondur. `@tool` dekoratörü normal bir Python fonksiyonunu agent'ın seçip çağırabileceği bir araca dönüştürür. Fonksiyonun docstring'i, agent'a aracın hangi sorularda kullanılacağını anlatır.

`tools.py` içinde iki araç vardır:

- `general_question_tool`: Genel bilgi, yazılım veya günlük yaşam sorularını doğrudan Gemini'ye gönderir. Doküman araması yapmaz.
- `mil_std_rag_tool`: MIL-STD dokümanıyla ilgili sorularda önce FAISS'ten ilgili chunk'ları getirir, sonra bu chunk'ları Gemini'ye `context` olarak vererek cevap üretir.

```text
Kullanıcı sorusu
  → Agent sorunun türünü belirler
  → Genel soruysa general_question_tool
  → Doküman sorusuysa mil_std_rag_tool
       → FAISS retrieval → context → Gemini cevabı
```

Bu ayrım, her soruda RAG çalıştırma gereksinimini ortadan kaldırır ve agent'ın doğru bilgi kaynağını seçmesini sağlar.

tools.py = ![alt text](image-3.png)
