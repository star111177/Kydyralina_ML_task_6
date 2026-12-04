"""Task 6 — Part C: sorting support messages. Kydyralina Akniet, student ID S24072633, variant 1 (24072633 % 4 = 1).

Run:  python part_c.py  -> writes topics.csv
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



# ---------------------------------------------------------------- Part C: sorting support messages
def part_c():
    print("\n=== Part C: ticket topics ===")
    train = pd.read_csv(DATA / "messages_train.csv")
    test = pd.read_csv(DATA / "messages_test.csv")

    # The helpdesk reference line ("Ref KZ-K4, desk K4") matches the topic in train
    # (~99 %) but is random in test, so it is a leak -> removed before training.
    def clean(s):
        return s.str.replace(r"\s*Ref KZ-\w+, desk \w+\s*$", "", regex=True)

    desk_tr = train["text"].str.extract(r"desk (\w+)\s*$")[0]
    desk_te = test["text"].str.extract(r"desk (\w+)\s*$")[0]
    print("train desk vs topic:\n", pd.crosstab(desk_tr, train["topic"]))

    Xtr, y = clean(train["text"]), train["topic"]
    def make_model():
        return make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2),
            LogisticRegression(C=1, max_iter=3000))

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pred_cv = cross_val_predict(make_model(), Xtr, y, cv=cv)
    print(f"CV macro-F1 (ref line removed): {f1_score(y, pred_cv, average='macro'):.3f}")
    pred_leak = cross_val_predict(make_model(), train["text"], y, cv=cv)
    print(f"CV macro-F1 WITH ref line (misleading): {f1_score(y, pred_leak, average='macro'):.3f}")
    print(f1_score(y, pred_cv, average=None, labels=sorted(y.unique())).round(3), sorted(y.unique()))

    model = make_model().fit(Xtr, y)
    vec, clf = model[0], model[1]
    vocab = np.array(vec.get_feature_names_out())
    for i, topic in enumerate(clf.classes_):
        top = vocab[np.argsort(-clf.coef_[i])[:10]]
        print(f"{topic:8s}: {', '.join(top)}")

    pred = model.predict(clean(test["text"]))
    print("test desk vs predicted topic (desk is random in test):\n", pd.crosstab(desk_te, pred))
    pd.DataFrame({"message_id": test["message_id"], "topic": pred}).to_csv(ROOT / "topics.csv", index=False)
    print("wrote topics.csv", len(pred))


if __name__ == "__main__":
    part_c()
