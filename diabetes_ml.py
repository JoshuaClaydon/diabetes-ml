import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='darkgrid', palette='muted')
SEED = 42

# ── 1. LOAD ───────────────────────────────────────────────────────────────────
df = pd.read_csv('/Users/jjc/Downloads/diabetes.csv')

print("=" * 60)
print("DIABETES CLASSIFICATION — FULL ML PIPELINE")
print("=" * 60)

# ── 2. EDA ────────────────────────────────────────────────────────────────────
print(f"\n{'─'*40}\nDATASET OVERVIEW\n{'─'*40}")
print(f"Shape      : {df.shape}")
print(f"Target dist:\n{df['Outcome'].value_counts().to_string()}")
print(f"\nData types:\n{df.dtypes.to_string()}")
print(f"\nNull values:\n{df.isnull().sum().to_string()}")
print(f"\nDescriptive stats:\n{df.describe().round(2).to_string()}")

# Zero values in medical columns are physiologically impossible → treat as NaN
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
print(f"\nZero counts (likely missing) in medical columns:")
for c in zero_cols:
    n = (df[c] == 0).sum()
    print(f"  {c:25s}: {n}")

# ── Plot 1 — Outcome distribution ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
counts = df['Outcome'].value_counts()
axes[0].pie(counts, labels=['No Diabetes (0)', 'Diabetes (1)'],
            autopct='%1.1f%%', colors=['#4c72b0', '#dd8452'], startangle=90)
axes[0].set_title('Outcome Distribution')
counts.plot(kind='bar', ax=axes[1], color=['#4c72b0', '#dd8452'], edgecolor='white')
axes[1].set_xticklabels(['No Diabetes', 'Diabetes'], rotation=0)
axes[1].set_title('Class Counts')
axes[1].set_ylabel('Count')
plt.suptitle('Target Variable', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_1_outcome.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] plot_1_outcome.png")

# ── Plot 2 — Feature distributions ───────────────────────────────────────────
features = [c for c in df.columns if c != 'Outcome']
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for i, col in enumerate(features):
    axes[i].hist(df[df['Outcome'] == 0][col], bins=25, alpha=0.6, label='No Diabetes', color='#4c72b0')
    axes[i].hist(df[df['Outcome'] == 1][col], bins=25, alpha=0.6, label='Diabetes', color='#dd8452')
    axes[i].set_title(col)
    axes[i].legend(fontsize=7)
plt.suptitle('Feature Distributions by Outcome', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_2_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_2_distributions.png")

# ── Plot 3 — Correlation heatmap ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(df.corr(), dtype=bool))
sns.heatmap(df.corr().round(2), mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, ax=ax, linewidths=0.5)
ax.set_title('Feature Correlation Matrix', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_3_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_3_correlation.png")

# ── Plot 4 — Boxplots by outcome ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for i, col in enumerate(features):
    df.boxplot(column=col, by='Outcome', ax=axes[i],
               boxprops=dict(color='#4c72b0'),
               medianprops=dict(color='#dd8452', linewidth=2))
    axes[i].set_title(col)
    axes[i].set_xlabel('Outcome')
plt.suptitle('Feature Boxplots by Outcome', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_4_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_4_boxplots.png")

# ── 3. PREPROCESSING ──────────────────────────────────────────────────────────
print(f"\n{'─'*40}\nPREPROCESSING\n{'─'*40}")

df_clean = df.copy()
for col in zero_cols:
    median_val = df_clean.loc[df_clean[col] != 0, col].median()
    df_clean[col] = df_clean[col].replace(0, median_val)
    print(f"  {col:25s}: zeros → median ({median_val:.1f})")

X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"\nTrain size : {len(X_train)} | Test size: {len(X_test)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 4. TRAIN MODELS ───────────────────────────────────────────────────────────
print(f"\n{'─'*40}\nMODEL TRAINING (5-fold CV)\n{'─'*40}")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=SEED),
    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=SEED),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = {}

for name, model in models.items():
    Xs = X_train_s if name == 'Logistic Regression' else X_train
    scores = cross_val_score(model, Xs, y_train, cv=cv, scoring='roc_auc')
    cv_results[name] = scores
    print(f"  {name:25s}: AUC = {scores.mean():.4f} ± {scores.std():.4f}")

# ── 5. EVALUATE ON TEST SET ───────────────────────────────────────────────────
print(f"\n{'─'*40}\nTEST SET EVALUATION\n{'─'*40}")

trained = {}
for name, model in models.items():
    Xtr = X_train_s if name == 'Logistic Regression' else X_train.values
    Xte = X_test_s  if name == 'Logistic Regression' else X_test.values
    model.fit(Xtr, y_train)
    trained[name] = model
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    acc  = accuracy_score(y_test, preds)
    auc  = roc_auc_score(y_test, proba)
    print(f"\n  {name}")
    print(f"    Accuracy : {acc:.4f}")
    print(f"    ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, preds,
          target_names=['No Diabetes', 'Diabetes']))

# ── Plot 5 — Confusion matrices ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, trained.items()):
    Xte = X_test_s if name == 'Logistic Regression' else X_test.values
    preds = model.predict(Xte)
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=['No Diabetes', 'Diabetes']).plot(
        ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name)
plt.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plot_5_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] plot_5_confusion.png")

# ── Plot 6 — ROC curves ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
colors = ['#4c72b0', '#dd8452', '#55a868']
for (name, model), color in zip(trained.items(), colors):
    Xte = X_test_s if name == 'Logistic Regression' else X_test.values
    proba = model.predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, lw=2)
ax.plot([0,1],[0,1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('plot_6_roc.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_6_roc.png")

# ── Plot 7 — Feature importance (Random Forest) ───────────────────────────────
rf = trained['Random Forest']
importance = pd.Series(rf.feature_importances_, index=features).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
importance.plot(kind='barh', ax=ax, color='#4c72b0', edgecolor='white')
ax.set_title('Feature Importance — Random Forest', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig('plot_7_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_7_feature_importance.png")

# ── Plot 8 — CV score comparison ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
cv_df = pd.DataFrame(cv_results)
cv_df.boxplot(ax=ax)
ax.set_ylabel('ROC-AUC')
ax.set_title('Cross-Validation AUC Comparison', fontsize=13, fontweight='bold')
ax.set_ylim(0.5, 1.0)
plt.tight_layout()
plt.savefig('plot_8_cv_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] plot_8_cv_comparison.png")

print(f"\n{'='*60}")
print("DONE — 8 plots saved to current directory.")
print("="*60)
