import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Veriyi yükle
df = pd.read_csv("student_habits_performance.csv")

# Hedef değişken
y = df['exam_score']

# Gereksiz sütunları kaldır
X = df.drop(['student_id', 'exam_score'], axis=1)

# Sütun türlerini ayır
categorical_cols = X.select_dtypes(include='object').columns.tolist()
numerical_cols = X.select_dtypes(exclude='object').columns.tolist()

# Ön işleme: Kategorik veriler için OneHotEncoder
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ],
    remainder='passthrough'  # Sayısal verileri olduğu gibi geçir
)

# Pipeline: Ön işleme + Model
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Veriyi eğitim ve test olarak ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modeli eğit
model_pipeline.fit(X_train, y_train)

# Pipeline'ı kaydet
joblib.dump(model_pipeline, "C:/yapayzeka/final_model_pipeline.pkl")

print("✅ Model ve ön işleme pipeline'ı başarıyla eğitildi ve kaydedildi.")

