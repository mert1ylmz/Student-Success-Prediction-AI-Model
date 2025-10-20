# analysis_diagnostics.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import shap
import numpy as np

# 1. Veriyi yükle
CSV_PATH = "C:/yapayzeka/student_habits_performance.csv"
MODEL_PATH = "C:/yapayzeka/final_model_pipeline.pkl"
df = pd.read_csv(CSV_PATH)

# 2. Hedef ve girdiler
y = df['exam_score']
X = df.drop(['student_id', 'exam_score'], axis=1)

# 3. Modeli yükle
model = joblib.load(MODEL_PATH)
preprocessor = model.named_steps['preprocessor']
regressor = model.named_steps['regressor']

# 4. Korelasyon Analizi
plt.figure(figsize=(10, 6))
numerical_cols = X.select_dtypes(include='number')
corr_matrix = numerical_cols.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Sayısal Değişkenler Korelasyon Matrisi")
plt.tight_layout()
plt.show()

# 5. 'study_hours_per_day' etkisini çıkararak model eğitme
if 'study_hours_per_day' in X.columns:
    X_modified = X.drop(columns=['study_hours_per_day'])
else:
    print("'study_hours_per_day' zaten yok.")
    X_modified = X.copy()

X_train, X_test, y_train, y_test = train_test_split(X_modified, y, test_size=0.2, random_state=42)

# Aynı pipeline yapısını koruyarak yeniden eğitim (aynı regressor türüyle)
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

categorical_cols = X_modified.select_dtypes(include='object').columns.tolist()
numerical_cols = X_modified.select_dtypes(include='number').columns.tolist()

new_preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ('num', StandardScaler(), numerical_cols)
])

new_model = Pipeline(steps=[
    ('preprocessor', new_preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

new_model.fit(X_train, y_train)
y_pred = new_model.predict(X_test)

print("\n📊 'study_hours_per_day' OLMADAN model performansı:")
print(f"R2 Skoru: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred, squared=False):.4f}")

# 6. SHAP Açıklamaları (orijinal model)
print("\n🔍 SHAP analiz başlatılıyor...")

# SHAP için küçük bir örnekle çalışma yapılır (hız için)
X_sample = X.sample(n=100, random_state=42)
X_sample_transformed = preprocessor.transform(X_sample)

# Eğer sparse ise array'e dönüştür
if hasattr(X_sample_transformed, "toarray"):
    X_sample_transformed = X_sample_transformed.toarray()

# Doğru feature isimleri
categorical_columns = X.select_dtypes(include='object').columns.tolist()
numerical_columns = X.select_dtypes(include='number').columns.tolist()

ohe = preprocessor.named_transformers_['cat']
ohe_feature_names = ohe.get_feature_names_out(categorical_columns)
feature_names = list(ohe_feature_names) + numerical_columns

# SHAP açıklayıcı ve grafik
explainer = shap.TreeExplainer(regressor)
shap_values = explainer.shap_values(X_sample_transformed)

shap.summary_plot(shap_values, X_sample_transformed, feature_names=feature_names)



