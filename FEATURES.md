# API guide

[Quick start](README.md) · [Mixed columns](examples/train.mjs) · [Typed parameter search](examples/search.ts)

## Estimators

Call `fit(x, y)` to train and `predict(x)` to return one value per row. A fit returns the estimator. A second fit replaces its learned state. Call `clone()` for a fresh estimator with the same options. Accessing predictions before fitting raises `NotFittedError`.

Classifiers accept labels of one type per dataset, using strings, booleans or finite numbers. `score` returns accuracy. `predictProba` returns a row of probabilities in sorted `classes_` order. Regressors use one numeric target per row and score with R². Use two or more validation samples per fold for a defined R².

| Family | Classes | Options and results |
| --- | --- | --- |
| Least squares | `LinearRegression`, `Ridge` | `fitIntercept` defaults to true. Ridge adds `alpha`, default 1. Inspect `coef_`, `intercept_`, `rank_` and `singular_`. |
| Sparse coefficients | `Lasso`, `ElasticNet` | Cyclic coordinate descent with `alpha`, `positive`, `fitIntercept`, `maxIter` and `tol`. Elastic Net adds `l1Ratio`, default 0.5. |
| Logistic | `LogisticRegression` | Binary and multinomial L2 models with `alpha` or its reciprocal `C`, `fitIntercept`, `classWeight: "balanced"`, `maxIter` and `tol`. `decisionFunction` returns one score per binary row or one per class for multiclass rows. |
| Naive Bayes | `GaussianNB` | `varSmoothing`, `theta_`, `var_`, `classPrior_`, `classCount_` |
| Nearest neighbors | `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` | `nNeighbors` defaults to 5. Choose Euclidean or Manhattan distance via `metric` and uniform or distance-based `weights`. `kneighbors` returns sorted distances and row indices. |
| Trees | `DecisionTreeClassifier`, `DecisionTreeRegressor` | Gini or squared error. Set `maxDepth`, `minSamplesLeaf`, `minSamplesSplit`, `maxFeatures` and `randomState`. |
| Forests | `RandomForestClassifier`, `RandomForestRegressor` | Tree options plus `nEstimators` (100) and `bootstrap` (true). Classifiers average leaf probabilities. Inspect `featureImportances_` and `trees_`. |

The iterative linear models expose `converged_` and `nIter_`. Scaling features and increasing `maxIter` can help convergence. Regression and PCA use a dense Jacobi singular value decomposition. Tree features use float32 split precision.

Neighbor searches scan the fitted samples and preserve training order for equal distances. With `weights: "distance"`, exact matches share the full weight. Otherwise each weight is proportional to the reciprocal distance. For large datasets, plan for up to quadratic distance work in DBSCAN and silhouette scoring.

## Transformations

Use `fitTransform(x)` on training data and `transform(x)` on subsequent rows.

| Transformer | Behavior |
| --- | --- |
| `StandardScaler` | Population mean and variance with `withMean` and `withStd` |
| `MinMaxScaler` | `featureRange` defaults to [0, 1]. Spans below `10 * Number.EPSILON` use a unit denominator to keep rounding noise small. Use `clip` to bound future values. |
| `RobustScaler` | Median and percentile spread with `quantileRange`, `withCentering` and `withScaling` |
| `Normalizer` | Row-wise `norm` of `"l1"`, `"l2"` or `"max"` |
| `SimpleImputer` | Replace numeric `null` and `NaN` using `"mean"`, `"median"`, `"most_frequent"` or `"constant"` with `fillValue`. Choose constant for fully missing columns. |
| `OneHotEncoder` | Sorted `categories_`, dense output, `drop` set to `"first"` or `"if_binary"`. Set `handleUnknown: "ignore"` for all-zero encoding of unseen categories. Use `getFeatureNamesOut()` for column names. |
| `LabelEncoder` | Encode a one-dimensional target and recover the labels with `inverseTransform`. |
| `PolynomialFeatures` | `degree`, `includeBias` and `interactionOnly`. Output grows combinatorially with width and degree. |
| `PCA` | Center columns, select `nComponents` by count or variance fraction and optionally `whiten`. Inspect `components_`, `explainedVariance_` and `explainedVarianceRatio_`. |

The three column scalers and PCA provide `inverseTransform`. `RobustScaler` uses unit scale for interquartile ranges below ten times `Number.EPSILON`. Choose a `MinMaxScaler` feature range that gives each column a finite positive scale. A failed range check preserves the previously fitted model.

`ColumnTransformer` accepts groups of zero-based column indices and a transformer or `"passthrough"`. Output follows group order. Set `remainder: "passthrough"` to append unused numeric columns. Use `TransformerPipeline` for a sequence of transformations inside a group. `Pipeline(steps, estimator)` clones templates before fitting. The learned copies are available as `steps_` and `estimator_`.

## Clustering

- `KMeans` uses Lloyd iterations. Set `nClusters`, `nInit`, `maxIter`, `tol`, `randomState` and `init` (k-means++, random or initial centers). Use `fitPredict`, `predict`, `transform` for distances, and `score` for negative inertia.
- `DBSCAN` uses Euclidean neighborhoods with `eps` and `minSamples`. `fitPredict` assigns training rows to clusters and marks noise as −1. Inspect `coreSampleIndices_` and `components_`.

## Evaluation

`trainTestSplit(x, y, options)` returns `xTrain`, `xTest`, `yTrain`, `yTest`, `trainIndices` and `testIndices`. Set `testSize` to a fraction or count. Use `stratify: true` to preserve label proportions. Set a uint32 `randomState` for repeatable shuffling.

`crossValScore` and `crossValPredict` accept `{ cv }` with a fold count, `KFold`, `StratifiedKFold`, or a custom splitter. Classification defaults to stratified folds. `TimeSeriesSplit` provides expanding training windows with optional `gap`, `testSize` and `maxTrainSize` for scoring. Out-of-fold predictions require exactly one test appearance per sample. `GridSearchCV` maximizes the mean score. For error metrics, use a callback such as `scoring: (y, pred) => -meanAbsoluteError(y, pred)`.

| Task | Functions |
| --- | --- |
| Classification | `accuracyScore`, `balancedAccuracyScore`, `confusionMatrix`, `precisionScore`, `recallScore`, `f1Score` |
| Probability and ranking | `logLoss(y, probabilities, labels?)`, binary `rocAucScore(y, scores)` for the larger sorted label |
| Regression | `meanSquaredError`, `rootMeanSquaredError`, `meanAbsoluteError`, `r2Score` |
| Clustering | `silhouetteScore(x, labels)` |

Precision, recall and F1 accept `{ average: "binary", posLabel: 1 }` or macro, micro and weighted averaging. A zero denominator contributes zero.

## Train and serve by feature name

Use `NamedPredictor` to train on an `arrow-typescript` table and serve the fitted model from JSON records. The [typed delivery example](examples/named.ts) keeps distance first and stops second, even when their input order changes.

```js
import { tableFromArrays } from "arrow-typescript";
import { LinearRegression, NamedPredictor, loadNamedPredictor, saveModel } from "sklearn-typescript";

const deliveries = tableFromArrays({
  stops: [2, 1, 4, 3],
  distance: [1n, 2n, 3n, 4n],
  minutes: [5, 4, 11, 10],
});
const model = new NamedPredictor(new LinearRegression(), ["distance", "stops"]);
model.fit(deliveries, "minutes");
const restored = loadNamedPredictor(saveModel(model));
console.log(restored.predict([{ stops: 2, distance: 3, route: "A" }])); // [7]
```

- Supply the feature names in training order. For an existing fitted estimator or pipeline, use `new NamedPredictor(fittedModel, names)`. The saved model carries this order in `featureNamesIn_`.
- Pass a table, record batch or array of records to `fit`, `score`, `predict` and classifier `predictProba`. For `fit` and `score`, give a separate target column name or an aligned array of labels. Probability columns follow `classes_`.
- Names match exactly. Each record supplies every feature as an own property. Extra fields stay outside the model. Arrow projection reads only the selected vectors and preserves row order across slices and batches. For bounded prediction memory, call `predict` on each batch.
- Use finite numbers and integers in the JavaScript safe range, including Arrow 64-bit integers and `bigint` values. Convert decimals and timestamps to a chosen scale or unit before fitting. In a pipeline, route numeric `null` and `NaN` values through `SimpleImputer` and string or boolean categories through `OneHotEncoder`.

## Persistence

`saveModel` produces versioned JSON for a fitted built-in estimator or pipeline. Use `loadModel` and narrow by class, `loadPredictor` for positional inputs, or `loadNamedPredictor` for named inputs. Save a fitted search winner with `saveModel(search.bestEstimator_)` after checking that the winner exists. This format belongs to sklearn-typescript. Use trusted files and protect model data like training data, especially for neighbor models that retain samples and targets.

## Serve a fitted scikit-learn pipeline

The [Python exporter](python/sklearn_typescript.py) writes the same versioned JSON as
`saveModel`. Add the package's `python` folder to `PYTHONPATH` in the training environment.
For an npm installation, the folder is `node_modules/sklearn-typescript/python`.

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn_typescript import export_model

x, y = load_iris(return_X_y=True)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
export_model(model, "iris.json")
```

Serve `iris.json` with your app. A browser using a bundler can load it directly.

```js
import { loadPredictor } from "sklearn-typescript";

const response = await fetch("/iris.json");
if (!response.ok) throw new Error("Model request failed");
const model = loadPredictor(await response.text());
const rows = [[5.1, 3.5, 1.4, 0.2]];
console.log(model.classes_, model.predict(rows), model.predictProba(rows));
```

Use fitted `LogisticRegression` for binary sigmoid or multiclass softmax probabilities.
For numeric predictions, fit `LinearRegression` or `Ridge` with a one-dimensional
target and call `model.predict(rows)`. The exporter includes rank and singular
values when the solver provides them.

Supported preprocessing includes StandardScaler, numeric
SimpleImputer with NaN, OneHotEncoder and unweighted ColumnTransformer groups,
including nested preprocessing pipelines. Use `handle_unknown="ignore"` for all-zero
unseen categories. Choose `drop=None`, `"first"` or `"if_binary"` with individual
categories. Pass rows in training column order and JSON `null` for numeric missing
values handled by an imputer. Probability columns follow `model.classes_`.
The exported state is designed for inference. Keep the original fitted Python model
and training configuration for future training.
