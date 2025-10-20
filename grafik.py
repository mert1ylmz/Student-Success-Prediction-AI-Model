import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def load_data(path_csv):
    df = pd.read_csv(path_csv)
    y = df['exam_score']
    X = df.drop(['student_id', 'exam_score'], axis=1)
    return X, y

def plot_feature_importance(model, X):
    # Pipeline içindeki öğelere eriş
    preprocessor = model.named_steps['preprocessor']
    regressor = model.named_steps['regressor']

    # Eğitim verisini preprocessor'dan geçirerek transform edilmiş halini al
    X_preprocessed = preprocessor.transform(X)

    # Özellik adlarını sıraya uygun şekilde al
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Eğer doğrudan get_feature_names_out() yoksa manuel birleştir
        ohe = preprocessor.named_transformers_['cat']
        categorical_features = preprocessor.transformers_[0][2]
        numerical_features = preprocessor.transformers_[1][2]
        ohe_feature_names = ohe.get_feature_names_out(categorical_features)
        feature_names = list(ohe_feature_names) + list(numerical_features)

    # Önem değerlerini sırayla al
    importances = regressor.feature_importances_
    indices = importances.argsort()[::-1]

    # Görselleştirme
    plt.figure(figsize=(14, 6))
    plt.bar(range(len(importances)), importances[indices], align='center')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=60, ha='right')
    plt.title("Özellik Önem Skoru")
    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(model, X_test, y_test):
    y_pred = model.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Gerçek Not")
    plt.ylabel("Tahmin Edilen Not")
    plt.title("Gerçek vs Tahmin Edilen Notlar")
    plt.tight_layout()
    plt.show()
    return y_pred

def plot_error_distribution(y_test, y_pred):
    errors = y_test - y_pred
    plt.figure(figsize=(8, 4))
    plt.hist(errors, bins=20, edgecolor='k', alpha=0.7)
    plt.title("Tahmin Hatası Dağılımı")
    plt.xlabel("Hata (Gerçek - Tahmin)")
    plt.ylabel("Frekans")
    plt.tight_layout()
    plt.show()

def main():
    # 1. Veri ve pipeline'ı yükle
    CSV_PATH = "C:/yapayzeka/student_habits_performance.csv"
    MODEL_PATH = "C:/yapayzeka/final_model_pipeline.pkl"
    model = joblib.load(MODEL_PATH)

    # 2. Veriyi yükle
    X, y = load_data(CSV_PATH)

    # 3. Eğitim-test böl
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Özellik önem skorunu çiz
    plot_feature_importance(model, X)

    # 5. Gerçek vs tahmin edilen
    y_pred = plot_actual_vs_predicted(model, X_test, y_test)

    # 6. Hata dağılımı
    plot_error_distribution(y_test, y_pred)

if __name__ == "__main__":
    main()


