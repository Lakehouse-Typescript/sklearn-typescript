// Run `npm run demo` from the repository root.

import {
  ColumnTransformer,
  LogisticRegression,
  OneHotEncoder,
  Pipeline,
  SimpleImputer,
  StandardScaler,
  TransformerPipeline,
  crossValScore,
  loadPredictor,
  saveModel,
} from "sklearn-typescript";

const features = [
  [1, "web"],
  [2, "mobile"],
  [3, "web"],
  [null, "mobile"],
  [8, "mobile"],
  [9, "web"],
  [11, "web"],
  [12, "mobile"],
];
const labels = ["free", "free", "free", "free", "paid", "paid", "paid", "paid"];
const prep = new ColumnTransformer([
  {
    columns: [0],
    transformer: new TransformerPipeline([
      new SimpleImputer({ strategy: "median" }),
      new StandardScaler(),
    ]),
  },
  { columns: [1], transformer: new OneHotEncoder({ handleUnknown: "ignore" }) },
]);
const pipeline = new Pipeline([prep], new LogisticRegression());
const scores = crossValScore(pipeline, features, labels, { cv: 4 });
pipeline.fit(features, labels);
const json = saveModel(pipeline);
const restored = loadPredictor(json);
const query = [
  [2, "web"],
  [10, "store"],
];
console.log("Validation accuracy by fold", scores);
console.log("Predictions", restored.predict(query));
console.log("Probability columns", restored.classes_);
console.log("Probabilities", restored.predictProba(query));
