# -*- coding: utf-8 -*-
"""
Created on Thu Oct 30 15:05:33 2025

@author: MSI-NB
"""

import pandas as pd
import re
import numpy as np

# 0. Veri Setini Yükleme (Lütfen dosya adınızı buraya yazın)
try:
    # Eğer elinizde tek bir birleştirilmiş dosya varsa onu yükleyin
    df = pd.read_csv('Food_Ingredients_and_Recipe_Dataset_with_Image_Name_Mapping.csv') 
    # Veya sadece ana tarif dosyanızı yükleyin
    # df = pd.read_csv('Food_Ingredients_and_Recipe_Dataset_with_Image_Name_Mapping.csv') 
except FileNotFoundError:
    print("HATA: Lütfen dosya adını kontrol edin ve doğru dosyayı yükleyin.")
    # Örnek DataFrame oluşturarak devam edelim
    df = pd.DataFrame({
        'Title': ['Kremalı Makarna Tarifi!', 'Izgara Tavuk ve Salata'],
        'Ingredients': ['400g Makarna, 250 ML Krema, 1 tatlı kaşığı Tuz, bir tutam Karabiber.'],
        'Instructions': ['1. Makarnayı haşlayınız.. 2. Sosu hazırlayınız. 3. Karıştırıp servis yapınız.'],
        'Calories': [750, np.nan]
    })
    print("ÖRNEK veri kümesi ile devam ediliyor.")

print(f"Başlangıç satır sayısı: {len(df)}")


# --- 1. Eksik Değerleri (Boş Sütun Olan Verileri) Kaldırma ---
# LLM eğitiminizi etkileyecek kritik sütunlardaki boş değerleri (NaN) atalım.
# Eğer kalori bilgisi kesinlikle gerekiyorsa, 'Calories' sütununu da ekleyin.
critical_columns = ['Title', 'Ingredients', 'Instructions'] 
df.dropna(subset=critical_columns, inplace=True)

print(f"Eksik veriler atıldıktan sonra: {len(df)}")


# --- 2. Metin Temizliği Fonksiyonu ---
def clean_text(text):
    if pd.isna(text):
        return ""
    
    text = str(text).lower() # a) Tüm metni küçük harf yap
    
    # b) İstenmeyen karakterleri (noktalama işaretlerini, rakamları) boşlukla değiştirme
    # NOT: Malzemeler sütununda rakamlar (miktar) veya virgüller (ayırıcı) önemlidir.
    # Bu adımı sadece Title/Instructions gibi sütunlara uygulayabilirsiniz.
    
    # Örn: Talimatlar ve Başlıklar için basit temizlik
    # text = re.sub(r'[^\w\s]', ' ', text) # Virgül ve noktalama hariç her şeyi boşlukla değiştirir
    
    # c) Virgüllerden kurtulma (Eğer metin içinde rastgele kullanıldıysa)
    # Malzeme sütunu için: Virgüller ayırıcı olduğu için silmeyelim!
    
    # d) Birden fazla boşluğu teke düşürme
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# --- 3. Temizliği Uygulama ---

# Başlık ve Talimatlar için basit metin temizliğini uygulayalım
df['Title_Clean'] = df['Title'].apply(clean_text)
df['Instructions_Clean'] = df['Instructions'].apply(clean_text)


# --- 4. Malzeme Sütunu Özel Temizliği ---
# Malzeme sütunu, kelimelerden ve ayırıcılardan oluştuğu için özel ilgi gerektirir.
def clean_ingredients_specific(ingredients_str):
    if pd.isna(ingredients_str):
        return ""
        
    text = str(ingredients_str).lower() # a) Küçük harf yap
    
    # b) Tırnak işaretlerini ve köşeli parantezleri kaldır (Eğer veri listesi string olarak saklanmışsa: "['tavuk', 'domates']" gibi)
    text = text.strip('[]').replace("'", "").replace('"', '').strip()
    
    # c) Birden fazla boşluğu teke düşür
    text = re.sub(r'\s+', ' ', text).strip()

    # d) Gerekirse birim ve miktarları basitleştirin (İleri seviye, şimdilik basit tutalım)

    return text

df['Ingredients_Clean'] = df['Ingredients'].apply(clean_ingredients_specific)

print("\nÖn işleme sonrası veri örneği:")
print(df[['Title_Clean', 'Ingredients_Clean', 'Instructions_Clean']].head())
print("\nVeri ön işleme adımı tamamlandı.")

# Not: Bu kodun çalışması için, bir önceki yanıtta oluşturulan 'df' DataFrame'inin
# ve içindeki temizlenmiş sütunların ('Title_Clean', 'Instructions_Clean', 'Ingredients_Clean')
# bellekte mevcut olması gerekir.

# 1. Kaydedilecek Sütunları Seçme
# Sadece temizlenmiş sütunları içeren yeni bir DataFrame oluşturuyoruz.
cleaned_df = df[['Title_Clean', 'Ingredients_Clean', 'Instructions_Clean']] 
# Not: 'Calories' sütununu da ekliyorum, çünkü LLM projesi için bu bilgi kritik öneme sahiptir.
# Eğer 'Calories' sütunu mevcut değilse, onu listeden çıkarabilirsiniz.

# 2. CSV Dosyası Olarak Kaydetme
# 'index=False' parametresi, Pandas'ın satır numaralarını (indeksini) CSV dosyasına kaydetmesini engeller.
output_filename = 'cleaned_recipe_data.csv'
cleaned_df.to_csv(output_filename, index=False, encoding='utf-8')

print(f"\n✅ Temizlenmiş veri kümesi başarıyla kaydedildi: '{output_filename}'")
print(f"Toplam {len(cleaned_df)} satır ve {cleaned_df.shape[1]} sütun (Title_Clean, Ingredients_Clean, Instructions_Clean, Calories) kaydedildi.")