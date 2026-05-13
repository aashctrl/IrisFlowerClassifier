import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ── 1. Load from CSV ───────────────────────────────────────────────────────────
df = pd.read_csv('iris.csv')
X, y = df.drop('species', axis=1), df['species']

# ── 2. Split & scale ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 3. Train both models & pick the best ──────────────────────────────────────
models = [
    ('KNN',           KNeighborsClassifier(n_neighbors=5)),
    ('Decision Tree', DecisionTreeClassifier(max_depth=4, random_state=42)),
]
best_model, best_name, best_acc = None, '', 0

for name, model in models:
    model.fit(X_train_s, y_train)
    acc = model.score(X_test_s, y_test)
    cv  = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
    print(f"{name}: test={acc*100:.1f}%  CV={cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%")
    if acc > best_acc:
        best_model, best_name, best_acc = model, name, acc

print(f"\nBest model: {best_name} ({best_acc*100:.1f}%)")
print(classification_report(y_test, best_model.predict(X_test_s)))

# ── 4. Confusion matrix plot ──────────────────────────────────────────────────
ConfusionMatrixDisplay.from_estimator(best_model, X_test_s, y_test, colorbar=False)
plt.title(f'Confusion matrix — {best_name}')
plt.tight_layout()
plt.savefig('iris_confusion.png', dpi=150, bbox_inches='tight')
plt.show()

# ── 5. Predict a new flower ───────────────────────────────────────────────────
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)
new_scaled = scaler.transform(new_flower)
print(f"\nNew flower prediction: {best_model.predict(new_scaled)[0]}")