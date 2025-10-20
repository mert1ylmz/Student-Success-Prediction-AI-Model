# shap_analysis.py

import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 🔹 Dosya yolları
CSV_PATH = "C:/yapayzeka/student_habits_performance.csv"
MODEL_PATH = "C:/yapayzeka/final_model_pipeline.pkl"

# 🔹 Veriyi yükle
df = pd.read_csv(CSV_PATH)
y = df['exam_score']
X = df.drop(['student_id', 'exam_score'], axis=1)

# 🔹 Modeli yükle
model = joblib.load(MODEL_PATH)
preprocessor = model.named_steps['preprocessor']
regressor = model.named_steps['regressor']

# 🔹 Eğitim/Test böl
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔹 Performans değerlendirme
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)

print("\n📊 Model Performansı:")
print(f"R2 Skoru: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")

# 🔹 SHAP analizine hazırlık
print("\n🔍 SHAP analiz başlatılıyor...")

# 🔹 Giriş verisini dönüştür (DataFrame olarak)
X_transformed_array = preprocessor.transform(X)

# 🔹 Özellik adlarını al (doğru yöntem)
categorical_features = X.select_dtypes(include='object').columns.tolist()
numerical_features = X.select_dtypes(exclude='object').columns.tolist()

# 🔹 OneHotEncoder ile genişletilmiş isimleri al
ohe = preprocessor.named_transformers_['cat']
ohe_feature_names = ohe.get_feature_names_out(categorical_features)

# 🔹 Tüm sütun adlarını string formatına getir
numerical_features_str = list(map(str, numerical_features))
# 🔹 Final özellik isimleri
feature_names = list(ohe_feature_names) + list(numerical_features)

# 🔹 SHAP için DataFrame oluştur
X_transformed_df = pd.DataFrame(X_transformed_array, columns=feature_names)

# 🔹 SHAP açıklayıcıyı oluştur
explainer = shap.Explainer(regressor, X_transformed_df)
shap_values = explainer(X_transformed_df, check_additivity=False)

# 🔸 Beeswarm plot
shap.plots.beeswarm(shap_values, max_display=20)
plt.show()

# 🔸 Bar plot
shap.plots.bar(shap_values, max_display=20)
plt.show()


