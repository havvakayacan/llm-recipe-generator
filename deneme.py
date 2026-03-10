# ==========================================
# 1. KURULUM (İşte burayı değiştirdik!)
# ==========================================
# trl kütüphanesinin 0.8.6 sürümünü yüklüyoruz ki hata vermesin.SFTT rainer ile hatasız çalışması için
!pip install -q -U trl==0.8.6 transformers peft bitsandbytes torch accelerate
!pip install -q einops sentencepiece

# ==========================================
# 2. HAFIZA TEMİZLİĞİ VE AYARLAR
# ==========================================
import os
import gc
import torch
import pandas as pd
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# Colab'ın GPU hafızası sınırlı önceki işlemlerden kalan ereksiz tensorler durursa oom hatası alıyorum .Modele tertemiz ve maksimum kapasitede alan açıyorum
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["WANDB_DISABLED"] = "true"

# Çöp toplayıcıyı çalıştır
gc.collect()
torch.cuda.empty_cache()

print("🧹 Hafıza temizlendi ve optimize edildi.")

# ==========================================
# 3. VERİ SETİNİ HAZIRLAMA
# ==========================================
csv_file = "Food Ingredients and Recipe Dataset with Image Name Mapping.csv"

if not os.path.exists(csv_file):
    print("❌ HATA: CSV dosyan yok! Lütfen sol menüden yükle.")
    exit()

# Hız ve hafıza testi için sadece 20 satır alıyoruz
df = pd.read_csv(csv_file).dropna().head(20)

def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['Title'])):
        ing = example['Ingredients'][i].strip('[]').replace("'", "")
        # Kısa ve net prompt. model base değil talimat takip etmek üzere olan ınstruct bir model INST=özel şablon etiketi
        text = f"<s>[INST] Create a recipe: {ing} [/INST] Title: {example['Title'][i]} </s>"
        output_texts.append(text)
    return output_texts

dataset = Dataset.from_pandas(df)
print("✅ Veri hazır.")

# ==========================================
# 4. MODELİ YÜKLEME (4-BIT).Quantization tekniği kullandım
# ==========================================
print("⬇️ Model indiriliyor (Bu işlem biraz sürebilir)...")
model_name = "mistralai/Mistral-7B-Instruct-v0.1"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

# Gradient Checkpointing: Hafıza tasarrufunun kahramanı!
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("✅ Model yüklendi.")

# ==========================================
# 5. EĞİTİM AYARLARI.devasa işlem gücüm yok  ben burda peft yaptım(Ana modeli dondurdum,Adaptörler:q(query)_proj ve v(value)_proj) bu sayede modelin %100 ünü değil %1 ini eğittim ve sanki tamamını eğitmişim gibi bir perf aldım.
# ==========================================
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"]
)

training_args = TrainingArguments(
    output_dir="./mistral_mini_test",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=10, # Sadece 10 adımda bitir (Test için)
    learning_rate=2e-4,
    fp16=True,
    logging_steps=1,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True, # Kritik ayar:Hız gitti, hafıza geldi.Model tüm ara işlemleri hafızada tutmaz ihtiyaç duyuldukça hesaplar.bu ayarı açmasaydım oom hatası alırdım
    save_strategy="no",
)

# ARTIK BURASI HATA VERMEYECEK (Çünkü trl 0.8.6 yükledik)
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    max_seq_length=256,
    args=training_args
)

# ==========================================
# 6. BAŞLAT
# ==========================================
print("🚀 Eğitim Başlıyor...")
trainer.train()

print("🎉 TEBRİKLER! OOM Canavarını yendin ve modeli eğittin.")