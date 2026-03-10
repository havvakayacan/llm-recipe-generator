import pandas as pd
import numpy as np
import json
import re

# Dosya adlarını kontrol edin ve doğru olduğundan emin olun.
FILE_PATH_EPI_R = 'epi_r.csv' 
FILE_PATH_RECIPES = 'Food_Ingredients_and_Recipe_Dataset_with_Image_Name_Mapping.csv'

#df_epi_r = pd.read_csv(FILE_PATH_EPI_R)
df_recipes = pd.read_csv(FILE_PATH_RECIPES)

# --- 1. Veri Yükleme ---
print("--- 1. Veri Kümeleri Yükleniyor ---")
'''
try:
    df_epi_r = pd.read_csv(FILE_PATH_EPI_R)
    df_recipes = pd.read_csv(FILE_PATH_RECIPES)
    
except FileNotFoundError as e:
    print(f"HATA: Dosya bulunamadı: {e}")
    exit()

# --- 2. Sütun Standardizasyonu ve Temizliği (Birleştirme İçin Kritik) ---

# Sütun adlarını kontrol ederek eşleştirme yapıyoruz.
# epi_r.csv'nin başlık sütunu 'title' veya indeks 0, kalori sütunu 'calories' veya indeks 2 olabilir.
# Kesin sütun adlarını veri setinize göre ayarlayın.

try:
    # Örnek varsayımlar (Kaggle'daki yaygın adlar):
    df_epi_r.rename(columns={'title': 'Title', 'calories': 'Calories'}, inplace=True, errors='ignore') 
    df_recipes.rename(columns={'Title': 'Title', 'Ingredients': 'Ingredients', 'Instructions': 'Instructions'}, inplace=True, errors='ignore')
except KeyError:
    print("UYARI: Sütun adları standart isimlendirmeye uymuyor. Lütfen kod içindeki 'rename' kısmını kontrol edin.")
    pass

# Eşleştirme başarısını artırmak için başlıkları temizleyelim (noktalama, büyük/küçük harf)
def clean_title(title):
    if pd.isna(title): return ""
    # Sadece harf, rakam ve boşluk bırakarak temizle
    return re.sub(r'[^a-z0-9\s]', '', str(title).lower())

df_epi_r['Clean_Title'] = df_epi_r['Title'].apply(clean_title)
df_recipes['Clean_Title'] = df_recipes['Title'].apply(clean_title)

# --- 3. Veri Kümelerini Birleştirme ---
print(f"Başlangıç: Epicurious (Kalori): {len(df_epi_r)} tarif, Recipes (Malzeme): {len(df_recipes)} tarif.")

main_df = pd.merge(
    df_recipes[['Title', 'Ingredients', 'Instructions', 'Clean_Title']],
    df_epi_r[['Clean_Title', 'Calories']], # Sadece birleştirme anahtarını ve Kaloriyi al
    on='Clean_Title',
    how='inner' # Yalnızca her iki kümede de tam eşleşen tarifleri al
)
print(f"Birleştirme sonrası toplam tarif sayısı: {len(main_df)}")


# --- 4. Veri Temizliği ve Filtreleme ---
print("--- 4. Veri Temizliği ve Filtreleme ---")

# a) Eksik Kalori Değerlerini Atma
main_df.dropna(subset=['Calories', 'Ingredients', 'Instructions'], inplace=True)
print(f"Eksik değer atıldıktan sonra: {len(main_df)}")

# b) Kalori Formatını Düzeltme ve Geçerli Aralık Filtresi
main_df['Calories'] = pd.to_numeric(main_df['Calories'], errors='coerce')
main_df.dropna(subset=['Calories'], inplace=True) # Dönüşmeyenleri at
main_df = main_df[(main_df['Calories'] > 50) & (main_df['Calories'] < 5000)] # Saçma değerleri at
print(f"Kalori filtresi uygulandıktan sonra: {len(main_df)}")

# c) Malzeme Temizliği (LLM Girdisi İçin)
# 'Ingredients' sütunu genellikle string içinde Python listesi formatındadır: "['malzeme 1', 'malzeme 2']"
def clean_ingredients(ingredients_str):
    if pd.isna(ingredients_str): return ""
    # Köşeli parantezleri, tırnakları ve gereksiz boşlukları kaldırır
    cleaned = ingredients_str.strip('[]').replace("'", "").replace('"', '').strip()
    return cleaned

main_df['Clean_Ingredients'] = main_df['Ingredients'].apply(clean_ingredients)
main_df.dropna(subset=['Clean_Ingredients'], inplace=True)
print(f"Son kullanılabilir tarif sayısı: {len(main_df)}")

# --- 5. LLM Prompt/Completion Çiftlerini Oluşturma ---

# Gerçek kalori etrafında rastgele bir aralık oluşturan fonksiyon
def create_calorie_range(actual_calorie):
    # Modelin genelleme yapması için rastgele bir aralık oluşturulur
    offset = np.random.randint(100, 300) # Gerçek değerden 100-300 aralığında sapma
    lower = max(100, actual_calorie - offset)
    upper = actual_calorie + offset
    # Gerçek kalori bu aralık içinde kalacaktır.
    return f"{int(lower)}-{int(upper)} kcal"

training_data = []

for index, row in main_df.iterrows():
    actual_calorie = row['Calories']
    calorie_range = create_calorie_range(actual_calorie)

    # --- PROMPT (Giriş) ---
    prompt_text = (
        f"Elimdeki malzemeler: {row['Clean_Ingredients']}. "
        f"Lütfen kalorisi {calorie_range} aralığında olan bir yemek öner."
    )

    # --- COMPLETION (Beklenen Çıktı) ---
    completion_text = (
        f"Önerilen yemek: {row['Title']}. "
        f"Tahmini kalori: {int(actual_calorie)} kcal. "
        f"Tarif Talimatları: {row['Instructions']}"
    )

    training_data.append({
        "prompt": prompt_text,
        "completion": completion_text
    })

# --- 6. JSONL Formatında Kaydetme ---
with open('llm_training_data.jsonl', 'w', encoding='utf-8') as f:
    for entry in training_data:
        # JSONL formatı için her satırda bir JSON nesnesi
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

print(f"\n🔥 LLM eğitim verisi (llm_training_data.jsonl) başarıyla oluşturuldu! Toplam {len(training_data)} adet eğitim örneği hazır.")

'''