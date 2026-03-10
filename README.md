# 🍳 Turkish LLM Recipe Generator (Mistral-7B Fine-Tuning)

Bu proje, **Mistral-7B Instruct** büyük dil modelini (LLM) kullanarak, kullanıcının verdiği malzemelere göre Türkçe yemek tarifleri üretmek üzere geliştirilmiştir. Proje, veri setinin hazırlanmasından modelin düşük kaynaklarla (GPU) eğitilmesine kadar tüm uçtan uca süreci kapsamaktadır.

## 🚀 Proje Öne Çıkanları
- **Hafıza Optimizasyonu:** Google Colab ortamında **4-bit Quantization (bitsandbytes)** ve **Gradient Checkpointing** teknikleri kullanılarak bellek hataları aşılmıştır.
- **Efektif Eğitim (PEFT):** Modelin tamamı yerine sadece belirli katmanlar **LoRA** ile eğitilerek yüksek performans elde edilmiştir.
- **Özel Veri Hattı:** Ham tarif verileri temizlenmiş ve modelin anlayacağı `prompt-completion` formatına dönüştürülmüştür.

## 🛠️ Teknik Yığın (Tech Stack)
* **Dil:** Python 3.10+
* **Kütüphaneler:** HuggingFace (Transformers, PEFT, TRL, Accelerate)
* **Model:** Mistral-7B-Instruct-v0.2
* **Veri İşleme:** Pandas, NumPy, JSONL formatlama

## 📁 Proje Yapısı
- **`deneme.py`**: Modelin yüklenmesi, SFTTrainer ile eğitilmesi ve tarif üretme (inference) süreçlerini içerir.
- **`veri_on_isleme.py`**: Ham verilerin temizlendiği ve düzenlendiği modül.
- **`main.py`**: Veri setini LLM eğitim formatına sokma sürecini yönetir.
- **`llm_turkish_training_data.jsonl`**: Fine-tuning için hazırlanan Türkçe eğitim seti örneği.

## 📊 Örnek Çalışma
**Giriş:** "makarna, krema, mantar"
**Model Çıktısı:** "Önerilen yemek: Kremalı Mantarlı Makarna. Tarif Talimatları: ..."

---
**Hazırlayan:** Havva Sultan Kayacan  
*Mehmet Akif Ersoy Üniversitesi - Bilgisayar Mühendisliği Öğrencisi*
