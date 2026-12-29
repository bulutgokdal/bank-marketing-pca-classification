import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv('bank-additional-full.csv', sep=';')

print("Shape:", df.shape)
print(df.head())
print(df['y'].value_counts())
print(df['y'].value_counts(normalize=True) * 100)

clean = df.drop_duplicates().copy()
clean['previously_contacted'] = clean['pdays'].ne(999).astype(int)
clean['pdays'] = clean['pdays'].replace(999, -1)

X = clean.drop(columns=['y', 'duration'])
y = clean['y'].eq('yes').astype(int)

numeric_cols = X.select_dtypes(include='number').columns.tolist()
categorical_cols = X.select_dtypes(exclude='number').columns.tolist()

print("Cleaned rows:", len(clean))
print("Numeric columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))

corr = X[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
cax = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
fig.colorbar(cax)

ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
ax.set_yticklabels(numeric_cols)

for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', color='black', fontsize=8)

ax.set_title('Correlation Heatmap of Numerical Features')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
plt.show()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train[numeric_cols])

pca = PCA()
pca.fit(X_train_num_scaled)

explained_var = pca.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

for i, (ev, cv) in enumerate(zip(explained_var, cumulative_var), start=1):
    print(f"PC{i}: {ev:.4f} (Cumulative: {cv:.4f})")

components = range(1, len(explained_var) + 1)

plt.figure(figsize=(8, 5))
plt.bar(components, explained_var, alpha=0.7, label='Individual explained variance')
plt.plot(components, cumulative_var, marker='o', color='red', label='Cumulative explained variance')
plt.axhline(y=0.90, color='green', linestyle='--', label='90% threshold')
plt.xticks(components)
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('PCA Explained Variance Ratio')
plt.legend()
plt.tight_layout()
plt.savefig('pca_variance.png', dpi=300)
plt.show()