"""Task 6 — Part A: who will leave. Kydyralina Akniet, student ID S24072633, variant 1 (24072633 % 4 = 1).

Run:  python part_a.py  -> writes churn_scores.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "variant_1"
SEED = 2633  # last 4 digits of student ID S24072633



# ---------------------------------------------------------------- Part A: who will leave
def part_a():
    print("=== Part A: churn ===")
    train = pd.read_csv(DATA / "churn_train.csv")
    test = pd.read_csv(DATA / "churn_test.csv")

    cat = ["city", "plan", "contract"]
    num = ["age", "tenure_months", "monthly_fee_tg", "data_used_gb",
           "support_calls_90d", "late_payments_12m", "outages_90d"]
    # Left out: customer_id (identifier) and days_since_last_login
    # (measured up to the EXPORT date: 15 Sep for train, i.e. after the churn
    # happened, but 1 Sep for test -> target leakage, corr with churned = 0.85).
    y = train["churned"].to_numpy()

    def make_model():
        prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                  ("num", "passthrough", num)])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                             max_depth=3, random_state=SEED)
        return make_pipeline(prep, clf)

    def precision_at_10(y_true, score):
        k = int(round(0.10 * len(y_true)))
        return y_true[np.argsort(-score)[:k]].mean()

    # Honest estimate: out-of-fold scores, 5-fold stratified CV, 3 repeats.
    p10s, aucs = [], []
    for rep in range(3):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        s = cross_val_predict(make_model(), train, y, cv=cv, method="predict_proba")[:, 1]
        p10s.append(precision_at_10(y, s))
        aucs.append(roc_auc_score(y, s))
    print(f"base churn rate: {y.mean():.3f}")
    print(f"CV precision@10%: {np.mean(p10s):.3f} (runs: {np.round(p10s, 3)}), ROC AUC {np.mean(aucs):.3f}")

    # For comparison only: the leaky column makes CV look unrealistically good.
    leak = train[["days_since_last_login"]].corrwith(train["churned"]).iloc[0]
    print(f"corr(days_since_last_login, churned) = {leak:.2f}  -> dropped")

    model = make_model().fit(train, y)
    out = pd.DataFrame({"customer_id": test["customer_id"],
                        "score": model.predict_proba(test)[:, 1]})
    out.to_csv(ROOT / "churn_scores.csv", index=False)
    print("wrote churn_scores.csv", out.shape)


if __name__ == "__main__":
    part_a()
