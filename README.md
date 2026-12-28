# Sklearn TypeScript — Machine learning pipelines for JavaScript

Train a classifier in Node.js and run the saved model in a browser. This independent implementation follows scikit-learn conventions for tabular data, including preprocessing, cross-validation and prediction.

Node.js 20+ · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/sklearn-typescript/blob/main/FEATURES.md) · [Model selection and evaluation](GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

Run the [training demo](examples/train.mjs) from the checkout.

```sh
npm ci
npm run demo
```

## Train a classifier

Save this as `predict.mjs` in the built checkout and run `node predict.mjs`. The two features are sessions and minutes spent in an app.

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

Each fold fits its own scaler and classifier. The final pipeline learns from all six rows and saves the scaling statistics and weights together. The restored model predicts `free` and `paid`.

Run `npm pack` to create a local archive. In TypeScript, use `new LogisticRegression<string>()` for text labels.

[Predict delivery time](examples/delivery.mjs) · [Tune parameters](examples/search.ts) · [Find clusters](GUIDE.md#find-clusters) · [Reference checks](reference/README.md)

[Use a Python-trained classifier or regressor in a browser](FEATURES.md#serve-a-fitted-scikit-learn-pipeline)
