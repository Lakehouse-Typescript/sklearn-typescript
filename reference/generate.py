"""Generate deterministic comparison cases on stdout."""
import json
import sys
import numpy as np
import sklearn
from sklearn import metrics
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def case(seed):
    rng = np.random.RandomState(seed)
    n = 42 + seed % 11
    x = rng.randn(n, 5)
    query = rng.randn(8, 5)
    y = x[:, 0] - x[:, 2] + 0.2 * rng.randn(n)
    labels = np.arange(n) % (2 + seed % 3)
    rng.shuffle(labels)
    ids = np.arange(n)
    model = LogisticRegression(alpha=1/0.6, tol=1e-11, max_iter=500)
    model.fit(x, labels)
    prob = model.predict_proba(query)
    pca = PCA(n_components=3, svd_solver="full").fit(x)
    km = KMeans(n_clusters=3, random_state=seed, n_init=1).fit(x)
    db = DBSCAN(eps=1.35, min_samples=3).fit(x)
    estimates = {}
    for name, cls in [('LinearRegression', LinearRegression), ('Ridge', Ridge)]:
        for kind, a in [('tall', x), ('wide', x[:3]), ('singular', np.c_[x, x[:, 0] + x[:, 1]])]:
            est = cls().fit(a, y[:len(a)])
            estimates[name + kind] = est.coef_
    return {
        'seed': seed, 'x': x, 'y': y, 'query': query, 'labels': labels, 'estimates': estimates,
        'split': train_test_split(ids, random_state=seed, test_size=0.3),
        'stratified': train_test_split(ids, random_state=seed, test_size=0.3, stratify=labels),
        'folds': [t for _, t in KFold(4, shuffle=True, random_state=seed).split(x)],
        'classFolds': [t for _, t in StratifiedKFold(4, shuffle=True, random_state=seed).split(x, labels)],
        'cv': cross_val_score(make_pipeline(StandardScaler(), Ridge()), x, y, cv=4),
        'logistic': prob, 'nb': GaussianNB().fit(x, labels).predict_proba(query),
        'neighbors': KNeighborsClassifier(weights='distance').fit(x, labels).predict_proba(query),
        'neighborReg': KNeighborsRegressor().fit(x, y).predict(query),
        'tree': DecisionTreeRegressor(max_depth=3, random_state=seed).fit(x, y).predict(query),
        'treeClass': DecisionTreeClassifier(max_depth=5, random_state=seed).fit(x, labels).predict_proba(query),
        'forest': RandomForestRegressor(n_estimators=7, max_depth=4, random_state=seed).fit(x, y).predict(query),
        'forestClass': RandomForestClassifier(n_estimators=7, max_depth=4, random_state=seed).fit(x, labels).predict_proba(query),
        'robust': RobustScaler().fit(x).transform(query),
        'normalizer': Normalizer().fit(x).transform(query),
        'lasso': Lasso(alpha=.05, tol=1e-12).fit(x, y).predict(query),
        'elastic': ElasticNet(alpha=.04, l1_ratio=.3, tol=1e-12).fit(x, y).predict(query),
        'standard': StandardScaler().fit(x).transform(query),
        'minmax': MinMaxScaler().fit(x).transform(query),
        'pca': pca.transform(query), 'explained': pca.explained_variance_ratio_,
        'centers': km.cluster_centers_, 'clusters': km.labels_, 'inertia': km.inertia_,
        'dbscan': db.labels_, 'silhouette': metrics.silhouette_score(x, km.labels_),
        'f1': metrics.f1_score(labels, km.labels_, average='weighted'),
        'loss': metrics.log_loss(labels[:8], prob, labels=model.classes_),
        'auc': metrics.roc_auc_score(labels == 0, np.round(x[:, 0], 1)),
    }


print(json.dumps(dict(version=sklearn.__version__, cases=[case(i) for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 2)]),
                 default=lambda a: a.tolist(), allow_nan=False))
