"""Task 6 — Part B: customer types and records to check. Kydyralina Akniet, student ID S24072633, variant 1 (24072633 % 4 = 1).

Run:  python part_b.py  -> writes segments.csv, unusual.csv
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



# ---------------------------------------------------------------- Part B: customer types and records to check
def part_b():
    print("\n=== Part B: segments and unusual records ===")
    usage = pd.read_csv(DATA / "usage.csv")
    usage_cols = ["data_gb", "voice_min", "roaming_days", "topups_per_month"]

    # Request 1 — segments.
    # account_number is an ID (no meaning as a number) -> dropped.
    # monthly_spend_tg is almost a linear function of usage (R^2 ~ 0.94) and is the
    # column damaged by the fault -> dropped so the errors do not move the groups.
    # Remaining columns are on very different scales (minutes ~ hundreds, roaming
    # days ~ units) -> StandardScaler so every column has equal weight in K-means.
    X = StandardScaler().fit_transform(usage[usage_cols])
    for k in range(2, 9):
        lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(X)
        print(f"k={k}: silhouette {silhouette_score(X, lab):.3f}")
    km = KMeans(4, n_init=50, random_state=SEED).fit(X)
    usage["segment"] = km.labels_
    profile = usage.groupby("segment")[["monthly_spend_tg"] + usage_cols].mean().round(1)
    profile["n"] = usage["segment"].value_counts().sort_index()
    print(profile)
    usage[["customer_id", "segment"]].to_csv(ROOT / "segments.csv", index=False)
    print("wrote segments.csv", usage.shape[0])

    # Request 2 — suspicious records.
    # The bill should follow the tariff: spend ~ a + b*data + c*voice + d*roaming.
    # Robust (Huber) regression so the wrong records do not pull the line,
    # then rank customers by |actual spend - expected spend|.
    reg = HuberRegressor(max_iter=1000).fit(usage[usage_cols], usage["monthly_spend_tg"])
    resid = usage["monthly_spend_tg"] - reg.predict(usage[usage_cols])
    print("tariff fit: intercept %.0f, coefs %s" % (reg.intercept_, dict(zip(usage_cols, reg.coef_.round(1)))))
    order = resid.abs().sort_values(ascending=False)
    print("largest |residuals| (tg):", order.values[:45].round(0))
    top40 = usage.loc[order.index[:40], ["customer_id"]]
    top40.to_csv(ROOT / "unusual.csv", index=False)
    print(f"40th |residual| = {order.values[39]:.0f}, 41st = {order.values[40]:.0f}; "
          f"too low: {(resid[order.index[:40]] < 0).sum()}, too high: {(resid[order.index[:40]] > 0).sum()}")
    print("wrote unusual.csv", top40.shape)


if __name__ == "__main__":
    part_b()
