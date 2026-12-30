"""Build test cases with Python training only. The browser receives the fitted state."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes, load_iris
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sklearn_typescript import dumps, export_model

folder = Path(sys.argv[1])
cases = {}


def compare(name, model, rows):
    export_model(model, folder / (name + ".json"))
    cases[name] = dict(
        rows=[[None if isinstance(v, float) and np.isnan(v) else v for v in row] for row in rows.tolist()],
        predictions=model.predict(rows).tolist(),
    )
    if hasattr(model, "predict_proba"):
        cases[name].update(labels=model.classes_.tolist(),
                           probabilities=model.predict_proba(rows).tolist())


x, y = load_iris(return_X_y=True)
train = np.arange(len(x)) % 5 != 0
for name, scale in [("iris", StandardScaler()), ("unscaled", StandardScaler(with_std=False))]:
    fitted = make_pipeline(scale, LogisticRegression(max_iter=1000)).fit(x[train], y[train])
    compare(name, fitted, x[~train])

training = np.array([[2, "red", 0], [np.nan, "blue", 0], [5, "red", 1],
                     [10, "blue", 1], [20, "red", 0], [18, "blue", 1]], dtype=object)
labels = ["low", "low", "low", "high", "high", "high"]
columns = ColumnTransformer([
    ("color", OneHotEncoder(handle_unknown="ignore"), [1]),
    ("value", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [0]),
], remainder="passthrough")
mixed = make_pipeline(columns, LogisticRegression()).fit(training, labels)
compare("mixed", mixed, np.array([[8, "red", 1], [14, "green", 0], [np.nan, "blue", 1]], dtype=object))
compare("binary", LogisticRegression().fit(x[train], y[train] == 0), x[~train])

names = ["fare", "color", "flag"]
reversed_rows = [dict(zip(names[::-1], row[::-1])) for row in cases["mixed"]["rows"]]
for name, model in [("named", mixed), ("preprocess", mixed[:-1])]:
    export_model(model, folder / (name + ".json"), feature_names=names)
    cases[name] = dict(cases["mixed"], named=True, rows=reversed_rows)
cases["preprocess"]["transformed"] = mixed[:-1].transform(
    np.array([[8, "red", 1], [14, "green", 0], [np.nan, "blue", 1]], dtype=object)
).tolist()
scaler = StandardScaler().fit(x[train])
export_model(scaler, folder / "scale.json")
cases["scale"] = dict(rows=x[~train].tolist(), transformed=scaler.transform(x[~train]).tolist())
for bad_names in [["a", "a", "b", "c"], ["one"], "abcd", ["a", "b", "c", 1]]:
    try:
        dumps(scaler, feature_names=bad_names)
    except ValueError:
        continue
    raise AssertionError("Expected invalid feature names to fail")

features, target = load_diabetes(return_X_y=True)
selection = np.arange(len(features)) % 5 != 0
for name, estimator in [
    ("linear", LinearRegression(fit_intercept=False)),
    ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=0.75))),
]:
    fitted = estimator.fit(features[selection], target[selection])
    compare(name, fitted, features[~selection])

for bad in [DecisionTreeClassifier().fit(x, y), LogisticRegression(), Ridge(),
            LinearRegression().fit(x, np.column_stack([y, y])),
            make_pipeline(StandardScaler(), Ridge()).fit(x, np.column_stack([y, y])),
            make_pipeline(OneHotEncoder(max_categories=3), LogisticRegression()).fit(x, y)]:
    try:
        dumps(bad)
    except (TypeError, ValueError):
        continue
    raise AssertionError("Expected unsupported or unfitted model to fail")
print(json.dumps(cases, allow_nan=False))
