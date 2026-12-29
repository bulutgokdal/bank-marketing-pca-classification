from pathlib import Path

import pandas as pd

csv_path = Path(__file__).with_name("bank-additional-full.csv")
df = pd.read_csv(csv_path, sep=";")

print("Satır ve sütun sayısı:", df.shape)
print("Tekrar eden satır sayısı:", df.duplicated().sum())
print(df["y"].value_counts())

import matplotlib.pyplot as plt

counts = df["y"].value_counts()

ax = counts.plot.bar(
    title="Term deposit subscriptions",
    xlabel="Subscription",
    ylabel="Number of customers",
    rot=0,
)
ax.bar_label(ax.containers[0], padding=3)
ax.margins(y=0.12)

plt.tight_layout()
plt.savefig(csv_path.with_name("class_distribution.png"), dpi=300)
plt.close()

print("\nBoş hücre sayısı:", df.isna().sum().sum())

unknown_counts = df.eq("unknown").sum()
print("\nSütunlara göre 'unknown' sayısı:")
print(unknown_counts[unknown_counts > 0])

print("\npdays = 999 olan kayıt sayısı:", df["pdays"].eq(999).sum())


from sklearn.model_selection import train_test_split

clean = df.drop_duplicates().copy()

clean["previously_contacted"] = clean["pdays"].ne(999).astype(int)
clean["pdays"] = clean["pdays"].replace(999, -1)

X = clean.drop(columns=["y", "duration"])
y = clean["y"].eq("yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print("\nTekrarlar kaldırıldıktan sonra kayıt sayısı:", len(clean))
print("Model girdi sütunu sayısı:", X.shape[1])
print("Eğitim kayıt sayısı:", len(X_train))
print("Test kayıt sayısı:", len(X_test))

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
#from sklearn.tree import DecisionTreeClassifier

numeric_columns = X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(exclude="number").columns

preprocessing = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_columns),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
])

models = {
    "Always no": DummyClassifier(strategy="constant", constant=0),
    "Logistic Regression": make_pipeline(
        preprocessing, LogisticRegression(max_iter=1000)
    ),
    #     "Decision Tree": make_pipeline(
#         preprocessing, DecisionTreeClassifier(max_depth=5, random_state=42)
#     ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metrics = {
    "F1": "f1",
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": "recall",
    "ROC-AUC": "roc_auc",
}

rows = []
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=metrics)
    row = {"Model": name}
    for metric in metrics:
        row[metric] = scores[f"test_{metric}"].mean()
    rows.append(row)

results = pd.DataFrame(rows)
print("\nInitial model results (5-fold cross-validation)")
print(results.round(3).to_string(index=False))

results.round(4).to_csv(csv_path.with_name("model_results.csv"), index=False)


from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict

predictions = cross_val_predict(
    models["Logistic Regression"], X_train, y_train, cv=cv
)

ConfusionMatrixDisplay.from_predictions(
    y_train, predictions, display_labels=["no", "yes"], cmap="Blues"
)
plt.title("Logistic Regression - Cross-validation predictions")
plt.tight_layout()
plt.savefig(csv_path.with_name("logistic_confusion_matrix.png"), dpi=300)
plt.close()

print("\nGrafik kaydedildi: logistic_confusion_matrix.png")