import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# 1. Veriyi yükle ve temizle
df = pd.read_csv("bank-additional-full.csv", sep=";")
clean = df.drop_duplicates().copy()
clean["previously_contacted"] = clean["pdays"].ne(999).astype(int)
clean["pdays"] = clean["pdays"].replace(999, -1)

X = clean.drop(columns=["y", "duration"])
y = clean["y"].eq("yes").astype(int)

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. En iyi iki modeli eğit
prep_no_pca = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

prep_pca = ColumnTransformer([
    ("num", Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
    ]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

lr_model = Pipeline([
    ("prep", prep_no_pca),
    ("clf", LogisticRegression(C=10, class_weight="balanced", max_iter=1000, random_state=42)),
])

dt_model = Pipeline([
    ("prep", prep_pca),
    ("clf", DecisionTreeClassifier(max_depth=7, class_weight="balanced", random_state=42)),
])

lr_model.fit(X_train, y_train)
dt_model.fit(X_train, y_train)

# Girilmeyen diğer sütunlar için veri setindeki en sık değerleri kullan
defaults = X_train.mode().iloc[0].to_dict()

# 3. Kullanıcıdan basit 5 soru al
print("\n=== CANLI ABONELİK TAHMİN DEMOSU ===")
age = int(input("1) Yaş (ör: 35): "))
job = input("2) Meslek (ör: admin., blue-collar, retired, student): ").strip()
education = input("3) Eğitim (ör: university.degree, high.school, basic.9y): ").strip()
pdays = int(input("4) Son aramadan geçen gün (hiç aranmadıysa -1): "))
euribor3m = float(input("5) Faiz oranı euribor3m (ör: 1.3 veya 4.9): "))

row = defaults.copy()
row["age"] = age
row["job"] = job
row["education"] = education
row["pdays"] = pdays
row["previously_contacted"] = 0 if pdays == -1 else 1
row["euribor3m"] = euribor3m

sample_df = pd.DataFrame([row])

# 4. Sonuçları ekrana bas
print("\n--- MODEL TAHMİNLERİ ---")
for name, model in [("LR (No PCA)", lr_model), ("DT (PCA 95%)", dt_model)]:
    pred = "EVET (Abone Olur)" if model.predict(sample_df)[0] == 1 else "HAYIR (Abone Olmaz)"
    prob = model.predict_proba(sample_df)[0][1] * 100
    print(f"{name:12s} -> {pred} | Olasılık: %{prob:.1f}")