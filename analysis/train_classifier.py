"""Train the engagement classifier from greet-everyone sessions (self-labelling).

Label: a greeted person engaged within the response window (tracks.csv,
engaged_after_greeting). Features: the person's state the first time they came
within --predict-distance (states.csv), i.e. before the greeting, so the model
never sees the response.

  pixi run train
  pixi run train --predict-distance 3.0 --include-baseline

Writes models/engagement.joblib. Use it with:
  pixi run launch policy:=predictive model_path:=models/engagement.joblib
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "greet_bot"))
from greet_bot.core.features import FEATURE_NAMES  # noqa: E402


def build_dataset(root: Path, predict_distance: float, include_baseline: bool) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "meta.json").exists()):
        policy = json.loads((d / "meta.json").read_text())["policy"]
        if policy == "predictive" or (policy == "baseline" and not include_baseline):
            continue  # predictive sessions are biased by the model that chose whom to greet
        tracks = pd.read_csv(d / "tracks.csv")
        states = pd.read_csv(d / "states.csv")
        if policy == "everyone":
            tracks = tracks[tracks["greeted"] == True]  # noqa: E712
            label_col = "engaged_after_greeting"
        else:
            label_col = "engaged"  # spontaneous engagement, no greeting
        for _, tr in tracks.iterrows():
            st = states[(states["track_id"] == tr["track_id"]) & (states["distance"] <= predict_distance)]
            if st.empty:
                continue
            first = st.iloc[0]
            closest_t = states.loc[states["track_id"] == tr["track_id"]].sort_values("distance").iloc[0]["t"]
            row = {k: first[k] for k in FEATURE_NAMES}
            row.update(session=d.name, policy=policy, label=int(bool(tr[label_col])),
                       lead_time=float(closest_t - first["t"]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/sessions")
    ap.add_argument("--predict-distance", type=float, default=3.0)
    ap.add_argument("--include-baseline", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="models/engagement.joblib")
    args = ap.parse_args()

    df = build_dataset(Path(args.dir), args.predict_distance, args.include_baseline)
    if df.empty or df["label"].nunique() < 2:
        raise SystemExit("Not enough labelled data: need greet-everyone sessions with both outcomes.")
    X, y = df[FEATURE_NAMES].to_numpy(), df["label"].to_numpy()
    print(f"{len(df)} examples from {df['session'].nunique()} sessions, "
          f"{y.sum()} positive ({y.mean():.0%}), median lead time {df['lead_time'].median():.1f} s")

    n_splits = int(min(5, np.bincount(y).min()))
    if n_splits < 2:
        raise SystemExit("Need at least 2 examples of each class for cross-validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "gboost": GradientBoostingClassifier(random_state=0),
    }
    results = {}
    for name, model in candidates.items():
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        yhat = (p >= args.threshold).astype(int)
        results[name] = dict(
            auc=roc_auc_score(y, p),
            precision=precision_score(y, yhat, zero_division=0),
            recall=recall_score(y, yhat, zero_division=0),
        )
        r = results[name]
        print(f"{name:9s} AUC {r['auc']:.3f}  precision {r['precision']:.3f}  recall {r['recall']:.3f}  ({n_splits}-fold CV)")

    best = max(results, key=lambda k: results[k]["auc"])
    model = candidates[best].fit(X, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_names": FEATURE_NAMES, "name": best, "cv": results,
                 "predict_distance": args.predict_distance, "n": len(df)}, args.out)
    print(f"saved {best} to {args.out}")


if __name__ == "__main__":
    main()
