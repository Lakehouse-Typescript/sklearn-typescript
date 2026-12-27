# Sklearn TypeScript — Machine learning pipelines

Train and evaluate machine learning pipelines in TypeScript. Fit a model in Node.js, save the fitted pipeline as JSON and make predictions in a browser. The library runs on dense arrays with zero runtime dependencies.

Node.js 20+ · [Quick start](#quick-start) · [Features](FEATURES.md) · [Examples](examples) · [Development](#development) · [License](#license)

## Quick start

From the checkout, build the package and run the training example.

```sh
npm ci
npm run demo
```

The [training example](examples/train.mjs) prints the accuracy for each fold, then predicts `free` and `paid` for two new rows after loading the saved model.

To use the package in another project, run `npm pack` here and install the resulting archive with `npm install /path/to/sklearn-typescript-0.1.0.tgz` there.

## Train a classifier

Save this example as `predict.mjs` and run `node predict.mjs`. Each row contains the number of sessions and minutes spent in an app.

```js
import {
  LogisticRegression, Pipeline, StandardScaler,
  crossValScore, saveModel, loadPredictor
} from "sklearn-typescript";

const x = [[1, 5], [2, 8], [2, 12], [7, 45], [8, 50], [9, 60]];
const y = ["free", "free", "free", "paid", "paid", "paid"];
const model = new Pipeline([new StandardScaler()], new LogisticRegression());

console.log(crossValScore(model, x, y, { cv: 3 })); // [1, 1, 1]
model.fit(x, y);
const restored = loadPredictor(saveModel(model));
console.log(restored.predict([[2, 10], [8, 55]])); // ["free", "paid"]
```

Each validation fold fits a fresh scaler and classifier on its training rows. The final `fit` learns from all six rows. The JSON contains both the scaler statistics and the classifier weights. For class probabilities, call `predictProba` and read the columns in `classes_` order.

## Estimate delivery time with median imputation

The [delivery example](examples/delivery.mjs) reads distance and stop counts from a pandas table. It fits the median imputer and scaler on past deliveries, then applies both to a new trip. NumPy checks the medians and SciPy checks the two nearest distances. The neighbors took 30 and 40 minutes, so the estimate is **35 minutes**.

To run the example with local packages, start in a directory containing all four checkouts. Each checkout needs its development dependencies installed. The commands build the archives and install them in a fresh directory.

```sh
demo=$(mktemp -d)
for package in numpy scipy pandas sklearn; do
  (cd "$package-typescript" && npm pack --pack-destination "$demo")
done
cd "$demo"
npm init -y
npm install ./*.tgz
node node_modules/sklearn-typescript/examples/delivery.mjs
```

A zero stop count is a measured value. Passing `{ naValue: NaN }` to `toMatrix` keeps missing stop counts distinct so the imputer can fill them from training data.

## Choose regularization by cross-validation

```js
import { GridSearchCV, Ridge } from "sklearn-typescript";

const x = [[1], [2], [3], [4], [5], [6]];
const y = [2, 4, 6, 8, 10, 12];
const search = new GridSearchCV(
  ({ alpha }) => new Ridge({ alpha }),
  { alpha: [0, 0.1, 1, 10] },
  { cv: 3 }
).fit(x, y);

console.log(search.bestParams_); // { alpha: 0 }
console.log(search.predict([[7]])); // [14] within floating-point precision
```

The search evaluates each candidate on the same folds. It refits the winner on the full input and exposes the per-fold scores in `cvResults_`.

## Evaluate predictions on held-out rows

Supply the observed values first and the predictions second. Root mean squared error (RMSE) has the same units as the target. R² compares the predictions with a constant prediction equal to the observed mean.

```js
import { r2Score, rootMeanSquaredError } from "sklearn-typescript";

const observed = [10, 14, 18];
const predicted = [11, 14, 17];
console.log(rootMeanSquaredError(observed, predicted).toFixed(2)); // 0.82
console.log(r2Score(observed, predicted)); // 0.9375
```

## Estimate a value from nearby observations

The two training stations below sit one and two kilometres from the query point. Distance weighting gives the closer station twice the influence. For a reading at a training station, the model averages the exact matches.

```js
import { KNeighborsRegressor } from "sklearn-typescript";

const model = new KNeighborsRegressor({ nNeighbors: 2, weights: "distance" });
model.fit([[1], [2]], [12, 18]);
console.log(model.predict([[0], [2]])); // [14, 18]
```

For labeled records in `pandas-typescript`, pass `frame.toMatrix(["temperature", "wind"])` to select finite numeric features in training order. Keep one target per row.

## Find clusters

```js
import { KMeans, silhouetteScore } from "sklearn-typescript";

const points = [[0, 0], [0, 1], [8, 8], [8, 9]];
const model = new KMeans({ nClusters: 2, randomState: 42 });
const labels = model.fitPredict(points);
console.log(model.clusterCenters_, silhouetteScore(points, labels));
```

## Scope

This independent implementation follows scikit-learn conventions for selected tabular workflows. Use camelCase for methods and options, trailing underscores for fitted values and `new LogisticRegression<string>()` for string predictions in TypeScript. Inputs are rectangular arrays with samples in rows. Numeric estimators use finite numbers. For mixed data, combine `ColumnTransformer`, `SimpleImputer` and `OneHotEncoder`.

The package ships ES modules and TypeScript declarations. Browser projects can import the package through a bundler or serve the compiled `dist` directory and import `index.js` as a module. Training and prediction run synchronously on the CPU. A Web Worker keeps interactive pages responsive during longer fits.

## Guides

[Mixed data example](examples/train.mjs) · [Parameter search](examples/search.ts)

## Development

```sh
npm ci
npm run typecheck
npm test
npm run demo
npm pack
```

The test suite replays saved scikit-learn results. The [reference guide](reference/README.md) explains how to run the larger comparison locally.

## License

[Apache License 2.0](LICENSE)
