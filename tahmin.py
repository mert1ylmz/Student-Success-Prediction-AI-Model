import joblib
import pandas as pd

# Pipeline'ı yükle
pipeline = joblib.load("C:/yapayzeka/final_model_pipeline.pkl")

# Kullanıcıdan veri al
user_input = {
    'age': int(input("Yaş: ")),
    'gender': input("Cinsiyet (Male/Female): "),
    'study_hours_per_day': float(input("Günde kaç saat çalışıyor? ")),
    'social_media_hours': float(input("Günde kaç saat sosyal medya kullanıyor? ")),
    'netflix_hours': float(input("Günde kaç saat Netflix izliyor? ")),
    'part_time_job': input("Part-time iş var mı? (Yes/No): "),
    'attendance_percentage': float(input("Devamsızlık oranı (%): ")),
    'sleep_hours': float(input("Günde kaç saat uyuyor? ")),
    'diet_quality': input("Beslenme kalitesi (Fair/Good/Poor): "),
    'exercise_frequency': float(input("Haftalık egzersiz sayısı: ")),
    'parental_education_level': input("Aile eğitim düzeyi (örnek: High School, Bachelor, vs): "),
    'internet_quality': input("İnternet kalitesi (Poor/Average/Good): "),
    'mental_health_rating': float(input("Zihinsel sağlık (1-10): ")),  # float'a dikkat!
    'extracurricular_participation': input("Kulüp/faaliyetlere katılıyor mu? (Yes/No): ")
}

# DataFrame'e çevir
user_df = pd.DataFrame([user_input])

# Tahmin yap
try:
    prediction = pipeline.predict(user_df)[0]
    print(f"\n📊 Tahmin edilen sınav notu: {prediction:.2f}")
except Exception as e:
    print("🚨 Tahmin sırasında bir hata oluştu:", e)

