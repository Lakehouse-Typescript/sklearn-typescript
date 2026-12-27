"""Exercise default end-to-end workflows on three local scikit-learn datasets."""
import json

from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(loader, classification):
    x, y = loader(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x, y, random_state=42, stratify=y if classification else None
    )
    model = LogisticRegression(tol=1e-10, max_iter=500) if classification else Ridge()
    pipeline = make_pipeline(StandardScaler(), model).fit(train, labels)
    return dict(
        train=train.tolist(), test=test.tolist(), labels=labels.tolist(),
        truth=truth.tolist(), predictions=pipeline.predict(test).tolist(),
        score=pipeline.score(test, truth),
    )


print(json.dumps({
    "iris": evaluate(load_iris, True),
    "wine": evaluate(load_wine, True),
    "diabetes": evaluate(load_diabetes, False),
}))
