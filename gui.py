import tkinter as tk
from tkinter import messagebox
import joblib
import pandas as pd

# Modeli (Pipeline yapısı dahil) yükle
model = joblib.load("C:/yapayzeka/final_model_pipeline.pkl")

# Kullanıcıdan alınacak alanlar
fields = {
    'age': 'Yaş (17-24)',
    'gender': 'Cinsiyet (Male/Female)',
    'study_hours_per_day': 'Günde kaç saat ders çalışıyor?',
    'social_media_hours': 'Günde kaç saat sosyal medya?',
    'netflix_hours': 'Günde kaç saat Film?',
    'part_time_job': 'Part-time iş var mı? (Yes/No)',
    'attendance_percentage': 'Devamsızlık oranı (%)',
    'sleep_hours': 'Günde kaç saat uyuyor?',
    'diet_quality': 'Beslenme kalitesi (Fair/Good/Poor)',
    'exercise_frequency': 'Haftalık egzersiz sayısı',
    'parental_education_level': 'Aile eğitim düzeyi (High School/Master/Bachelor/None)',
    'internet_quality': 'İnternet kalitesi (Poor/Average/Good)',
    'mental_health_rating': 'Zihinsel sağlık (0-10)',
    'extracurricular_participation': 'Faaliyetlere katılıyor mu? (Yes/No)'
}

entries = {}

def predict_score():
    try:
        input_data = {}
        for key in fields:
            val = entries[key].get().strip()

            # Sayısal alanlar için sınır kontrolü
            if key == 'age':
                val = int(val)
                if not (17 <= val <= 24):
                    raise ValueError("Yaş 17 ile 24 arasında olmalıdır.")
            elif key == 'study_hours_per_day':
                val = float(val)
                if not (0 <= val <= 10):
                    raise ValueError("Çalışma süresi 0 ile 10 saat arasında olmalıdır.")
            elif key == 'social_media_hours':
                val = float(val)
                if not (0 <= val <= 10):
                    raise ValueError("Sosyal medya süresi 0 ile 10 saat arasında olmalıdır.")
            elif key == 'netflix_hours':
                val = float(val)
                if not (0 <= val <= 10):
                    raise ValueError("Film izleme süresi 0 ile 10 saat arasında olmalıdır.")
            elif key == 'mental_health_rating':
                val = float(val)
                if not (0 <= val <= 10):
                    raise ValueError("Zihinsel sağlık 0 ile 10 arasında olmalıdır.")
            elif key == 'attendance_percentage':
                val = float(val)
                if not (20 <= val <= 100):
                    raise ValueError("Devamsızlık oranı %20 ile %100 arasında olmalıdır.")
            elif key == 'sleep_hours':
                val = float(val)
                if not (3.2 <= val <= 10):
                    raise ValueError("Uyku süresi 3.2 ile 10 saat arasında olmalıdır.")
            elif key == 'exercise_frequency':
                val = int(val)
                if not (0 <= val <= 7):  # örnek sınır, haftalık
                    raise ValueError("Egzersiz sayısı 0 ile 7 arasında olmalıdır.")
            else:
                # Metinsel alanlar için doğrudan al
                val = val

            input_data[key] = val

        # DataFrame oluştur
        user_df = pd.DataFrame([input_data])

        # Tahmin yap
        prediction = model.predict(user_df)[0]
        messagebox.showinfo("Tahmin Sonucu", f"Tahmin edilen akademik başarı oranı: {prediction:.2f}")

    except ValueError as ve:
        messagebox.showerror("Geçersiz Giriş", str(ve))
    except Exception as e:
        messagebox.showerror("Hata", str(e))


# Arayüz oluştur
root = tk.Tk()
root.title("Akademik Başarı Tahmini Uygulaması")

frame = tk.Frame(root, padx=10, pady=10)
frame.pack()

# Alanları ekle
for i, (key, label) in enumerate(fields.items()):
    tk.Label(frame, text=label).grid(row=i, column=0, sticky="e", pady=2)
    entry = tk.Entry(frame, width=30)
    entry.grid(row=i, column=1, pady=2)
    entries[key] = entry

# Tahmin butonu
tk.Button(root, text="Tahmin Et", command=predict_score, bg="lightblue").pack(pady=10)

root.mainloop()

