import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def soft_voting(X_test, y_test, xgb_model, catboost_model, lgbm_model):
    model_probabilities = [
        xgb_model.predict_proba(X_test)[:, 1],
        catboost_model.predict_proba(X_test)[:, 1],
        lgbm_model.predict_proba(X_test)[:, 1],
    ]

    y_pred_proba = np.mean(model_probabilities, axis=0)
    y_pred = (y_pred_proba >= 0.5).astype(int)

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }
    return results, y_pred, y_pred_proba


def stacking_ensemble(
    X_train,
    y_train,
    X_test,
    y_test,
    xgb_model,
    knn_model,
    lr_model,
    rf_model,
):
    lr_model.set_params(model__max_iter=5000)

    estimators = [
        ("xgb", xgb_model),
        ("knn", knn_model),
        ("lr", lr_model),
        ("rf", rf_model),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    stacking_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=5000),
        stack_method="predict_proba",
        cv=cv,
        n_jobs=-1,
    )
    stacking_model.fit(X_train, y_train)

    y_pred_proba = stacking_model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_pred_proba),
        "pr_auc": average_precision_score(y_test, y_pred_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return results, y_pred, y_pred_proba, stacking_model