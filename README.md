# Sklearn TypeScript - Train and evaluate machine learning pipelines

Train a classifier in Node.js and use it in a browser. The saved pipeline includes the preprocessing steps, so new data goes through the same transformations as the training data. This independent TypeScript library follows scikit-learn conventions for tabular data and cross-validation.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Score a revised delivery](#score-a-revised-delivery) · [Features](https://github.com/Lakehouse-Typescript/sklearn-typescript/blob/main/FEATURES.md) · [Model selection and evaluation](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

Run the [training demo](examples/train.mjs) from the repository root. It saves a pipeline, loads it again and classifies two visitors.

```sh
npm ci
npm run demo
```

The first prediction is `free` and the second is `paid`. The probability columns follow the same class order.

## Train a classifier

Here each row contains a visitor’s session count and time in the app, in minutes. Save this as `predict.mjs` in the repository root and run `node predict.mjs`.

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

Each of the three validation folds fits its own scaler and classifier. All three score 1 on this small dataset. The final pipeline trains on all six rows and saves the scaling statistics with the weights.

Run `npm pack` to create a local archive. In TypeScript, use `new LogisticRegression<string>()` for text labels.

[Predict delivery time](examples/delivery.mjs) · [Tune parameters](examples/search.ts) · [Find clusters](GUIDE.md#find-clusters) · [Reference checks](reference/README.md)

## Score a revised delivery

In the [delivery model example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/feature-serving.md), training reads the original Hudi snapshot. Scoring uses the revised distance. Compare the estimates from the two models for the same delivery ID.

[Use a Python-trained classifier or regressor in a browser](FEATURES.md#serve-a-fitted-scikit-learn-pipeline)

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `LogisticRegression`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { LogisticRegression } from 'sklearn-typescript'; console.log(LogisticRegression.name)")
```
