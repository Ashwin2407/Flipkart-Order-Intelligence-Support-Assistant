import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("orders_dataset.csv")

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print(f"\nOverall return rate: {df['returned'].mean() * 100:.2f}%")
print(f"Missing rating_given: {df['rating_given'].isna().mean() * 100:.2f}%")

print("\nReturn rate by product category:")
print(
    df.groupby("product_category")["returned"]
    .mean()
    .mul(100)
    .round(2)
)

print("\nReturn rate by payment method:")
print(
    df.groupby("payment_method")["returned"]
    .mean()
    .mul(100)
    .round(2)
)

cod_missing = (
    df.loc[df["payment_method"] == "COD", "rating_given"]
    .isna()
    .mean()
    * 100
)

non_cod_missing = (
    df.loc[df["payment_method"] != "COD", "rating_given"]
    .isna()
    .mean()
    * 100
)

print("\nMissing rating rate by payment group:")
print(f"COD: {cod_missing:.2f}%")
print(f"Non-COD: {non_cod_missing:.2f}%")
print(f"Gap: {cod_missing - non_cod_missing:.2f} percentage points")

print(
    "\nMissingness classification: MAR "
    "(Missing At Random) because rating_given missingness depends "
    "on the observed payment_method column. COD orders have a "
    "substantially higher missing-rating rate than non-COD orders. "
    "This is not MCAR because missingness depends on an observed "
    "variable, and it is not MNAR because the generator does not "
    "make missingness depend on the unobserved rating value itself."
)


# ============================================================
# 2. TRAIN / TEST SPLIT
# ============================================================

X = df.drop(columns=["order_id", "returned"])
y = df["returned"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTrain/Test split:")
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print(f"Training return rate: {y_train.mean() * 100:.2f}%")
print(f"Test return rate: {y_test.mean() * 100:.2f}%")


# ============================================================
# 3. PREPROCESSING
# ============================================================

num_cols = [
    "price_inr",
    "discount_pct",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_distance_km",
    "delivery_days",
    "is_weekend_order",
    "rating_given",
]

cat_cols = [
    "product_category",
    "payment_method",
]

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols),
])


# ============================================================
# 4. DUMMY CLASSIFIER
# ============================================================

dummy = DummyClassifier(
    strategy="most_frequent",
    random_state=42
)

dummy.fit(X_train, y_train)

dummy_preds = dummy.predict(X_test)

print("\nDummyClassifier results:")
print(f"Accuracy: {accuracy_score(y_test, dummy_preds):.4f}")
print(
    f"F1-score (class 1): "
    f"{f1_score(y_test, dummy_preds, zero_division=0):.4f}"
)

print(
    "\nInterpretation: The DummyClassifier has high accuracy because "
    "it always predicts the majority class, but it has zero recall "
    "and zero F1 for returned orders. Therefore, high accuracy is "
    "misleading. The model must be compared against a baseline and "
    "evaluated using metrics aligned with the actual business problem."
)


# ============================================================
# 5. LOGISTIC REGRESSION
# ============================================================

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        LogisticRegression(
            class_weight="balanced",
            random_state=42,
            max_iter=1000
        ),
    ),
])

lr_pipeline.fit(X_train, y_train)

lr_probs = lr_pipeline.predict_proba(X_test)[:, 1]
lr_preds = (lr_probs >= 0.5).astype(int)

lr_accuracy = accuracy_score(y_test, lr_preds)
lr_f1 = f1_score(y_test, lr_preds)
lr_recall = recall_score(y_test, lr_preds)
lr_precision = precision_score(y_test, lr_preds)
lr_roc_auc = roc_auc_score(y_test, lr_probs)

print("\nLogistic Regression results (threshold = 0.5):")
print(f"Accuracy: {lr_accuracy:.4f}")
print(f"F1-score: {lr_f1:.4f}")
print(f"Recall: {lr_recall:.4f}")
print(f"Precision: {lr_precision:.4f}")
print(f"ROC-AUC: {lr_roc_auc:.4f}")


# ============================================================
# 6. LOGISTIC REGRESSION THRESHOLD SWEEP
# ============================================================

thresholds = np.arange(0.10, 0.901, 0.01)

lr_threshold_results = []

for threshold in thresholds:
    preds = (lr_probs >= threshold).astype(int)

    lr_threshold_results.append({
        "threshold": round(threshold, 2),
        "precision": precision_score(
            y_test, preds, zero_division=0
        ),
        "recall": recall_score(
            y_test, preds, zero_division=0
        ),
        "f1": f1_score(
            y_test, preds, zero_division=0
        ),
    })

lr_threshold_df = pd.DataFrame(lr_threshold_results)

best_lr_row = lr_threshold_df.loc[
    lr_threshold_df["f1"].idxmax()
]

best_lr_threshold = best_lr_row["threshold"]
best_lr_f1 = best_lr_row["f1"]
best_lr_recall = best_lr_row["recall"]
best_lr_precision = best_lr_row["precision"]

print("\nBest Logistic Regression threshold:")
print(f"Threshold: {best_lr_threshold:.2f}")
print(f"F1: {best_lr_f1:.4f}")
print(f"Recall: {best_lr_recall:.4f}")
print(f"Precision: {best_lr_precision:.4f}")

print(
    f"Recall improvement: "
    f"{(best_lr_recall - lr_recall) * 100:.2f} percentage points"
)

print(
    f"Precision change: "
    f"{(best_lr_precision - lr_precision) * 100:.2f} percentage points"
)

print(
    "\nBusiness trade-off: Lowering the threshold makes the model "
    "more willing to flag an order as return-risk. This increases "
    "recall and reduces missed returns, but decreases precision and "
    "creates more false positives. The business is accepting more "
    "false positives to avoid missing likely returns."
)


# ============================================================
# 7. RANDOM FOREST + GRID SEARCH
# ============================================================

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
    ),
])

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [6, 10, None],
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    rf_pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

rf_probs = best_rf.predict_proba(X_test)[:, 1]

rf_test_roc_auc = roc_auc_score(
    y_test,
    rf_probs
)

print("\nRandom Forest GridSearch results:")
print("Best parameters:", grid_search.best_params_)
print(
    f"Best cross-validated ROC-AUC: "
    f"{grid_search.best_score_:.4f}"
)
print(
    f"Held-out test ROC-AUC: "
    f"{rf_test_roc_auc:.4f}"
)
print(
    f"CV/Test ROC-AUC difference: "
    f"{abs(grid_search.best_score_ - rf_test_roc_auc):.4f}"
)


# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================

rf_model = best_rf.named_steps["model"]

feature_names = (
    best_rf.named_steps["preprocessor"]
    .get_feature_names_out()
)

gini_df = pd.DataFrame({
    "transformed_feature": feature_names,
    "importance": rf_model.feature_importances_,
})

gini_df["transformed_feature"] = (
    gini_df["transformed_feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)


def get_original_feature(feature):
    for col in num_cols:
        if feature == col:
            return col

    for col in cat_cols:
        if feature.startswith(col + "_"):
            return col

    return feature


gini_df["original_feature"] = (
    gini_df["transformed_feature"]
    .apply(get_original_feature)
)

original_gini_df = (
    gini_df
    .groupby("original_feature", as_index=False)["importance"]
    .sum()
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

top5_features = original_gini_df.head(5)[
    "original_feature"
].tolist()

print("\nTop 5 original features:")
print(
    original_gini_df.head(5).to_string(index=False)
)


# ============================================================
# 9. PERMUTATION IMPORTANCE
# ============================================================

perm_result = permutation_importance(
    best_rf,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)

permutation_df = pd.DataFrame({
    "original_feature": X_test.columns,
    "permutation_importance": perm_result.importances_mean,
})

comparison_df = (
    original_gini_df[
        original_gini_df["original_feature"].isin(top5_features)
    ]
    .merge(
        permutation_df,
        on="original_feature",
        how="left"
    )
    .rename(
        columns={
            "importance": "impurity_importance"
        }
    )
)

comparison_df = comparison_df[
    [
        "original_feature",
        "impurity_importance",
        "permutation_importance",
    ]
].sort_values(
    "impurity_importance",
    ascending=False
).reset_index(drop=True)

print("\nPermutation importance for original top-5 features:")
print(comparison_df.to_string(index=False))

comparison_df["importance_drop"] = (
    comparison_df["impurity_importance"]
    - comparison_df["permutation_importance"]
)

largest_drop = comparison_df.loc[
    comparison_df["importance_drop"].idxmax()
]

print(
    "\nFeature losing the most importance under permutation:",
    largest_drop["original_feature"]
)

print(
    "\nImpurity-based importance can overrate a noisy continuous "
    "feature because continuous variables provide many possible "
    "split points, allowing a tree to find apparently useful splits "
    "even when the feature has weak real predictive signal."
)


# ============================================================
# 10. SUBGROUP ANALYSIS
# ============================================================

def subgroup_metrics(data, column, predictions):
    results = []

    for group_name, indices in data.groupby(column).groups.items():
        actual = y_test.loc[indices]
        predicted = predictions[
            X_test.index.get_indexer(indices)
        ]

        results.append({
            column: group_name,
            "rows": len(indices),
            "actual_return_rate": actual.mean(),
            "recall": recall_score(
                actual,
                predicted,
                zero_division=0
            ),
            "precision": precision_score(
                actual,
                predicted,
                zero_division=0
            ),
        })

    return pd.DataFrame(results)


# Use RF's final test-set threshold.
rf_preds = (rf_probs >= 0.5).astype(int)

category_metrics = subgroup_metrics(
    X_test,
    "product_category",
    rf_preds
)

payment_metrics = subgroup_metrics(
    X_test,
    "payment_method",
    rf_preds
)

overall_rf_recall = recall_score(
    y_test,
    rf_preds
)

overall_rf_precision = precision_score(
    y_test,
    rf_preds
)

print("\nRandom Forest performance by product category:")
print(category_metrics.to_string(index=False))

print("\nRandom Forest performance by payment method:")
print(payment_metrics.to_string(index=False))

print("\nOverall Random Forest performance:")
print(f"Recall: {overall_rf_recall:.4f}")
print(f"Precision: {overall_rf_precision:.4f}")

weakest_payment = payment_metrics.loc[
    payment_metrics["recall"].idxmin()
]

print(
    f"\nWeakest subgroup by recall: "
    f"{weakest_payment['payment_method']}"
)

print(
    "Proposed next step: test a category-specific threshold "
    "for this subgroup using validation data, so recall can be "
    "improved without changing the entire model."
)


# ============================================================
# 11. RANDOM FOREST THRESHOLD SWEEP ON TEST PROBABILITIES
# ============================================================

rf_threshold_results = []

for threshold in thresholds:
    preds = (rf_probs >= threshold).astype(int)

    rf_threshold_results.append({
        "threshold": round(threshold, 2),
        "precision": precision_score(
            y_test,
            preds,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            preds,
            zero_division=0
        ),
        "f1": f1_score(
            y_test,
            preds,
            zero_division=0
        ),
    })

rf_threshold_df = pd.DataFrame(
    rf_threshold_results
)

best_rf_row = rf_threshold_df.loc[
    rf_threshold_df["f1"].idxmax()
]

t_star_rf = float(best_rf_row["threshold"])
rf_best_f1 = best_rf_row["f1"]
rf_best_recall = best_rf_row["recall"]
rf_best_precision = best_rf_row["precision"]

print("\nRandom Forest threshold sweep:")
print(f"t*_rf: {t_star_rf:.2f}")
print(f"F1 at t*_rf: {rf_best_f1:.4f}")
print(f"Recall at t*_rf: {rf_best_recall:.4f}")
print(f"Precision at t*_rf: {rf_best_precision:.4f}")


# ============================================================
# 12. SAVE FINAL MODEL
# ============================================================

os.makedirs("models", exist_ok=True)

model_path = "models/return_risk_model.pkl"
threshold_path = "models/t_star_rf.txt"

joblib.dump(
    best_rf,
    model_path
)

with open(threshold_path, "w") as f:
    f.write(str(t_star_rf))


# ============================================================
# 13. FINAL ARTIFACT VERIFICATION
# ============================================================

loaded_model = joblib.load(model_path)

sample_probabilities = (
    loaded_model.predict_proba(X_test.iloc[:5])[:, 1]
)

print("\nFinal model saved to:", model_path)
print(
    "Saved model loaded successfully:",
    loaded_model is not None
)
print(
    "Loaded model predict_proba() sample:",
    np.round(sample_probabilities, 4)
)
print(f"t*_rf saved as: {t_star_rf:.2f}")

print("\nFinal artifact verification complete.")