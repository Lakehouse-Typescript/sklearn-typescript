import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import {
  Pipeline,
  StandardScaler,
  LogisticRegression,
  Ridge,
  saveModel,
  loadPredictor,
} from "../dist/index.js";
for (const [name, data] of Object.entries(
  JSON.parse(readFileSync(0, "utf8")),
)) {
  const { train, test, labels, truth, predictions, score } = data;
  const classifier = name !== "diabetes";
  const estimator = classifier
    ? new LogisticRegression({ tol: 1e-10, maxIter: 500 })
    : new Ridge();
  const model = new Pipeline([new StandardScaler()], estimator).fit(
    train,
    labels,
  );
  const restored = loadPredictor(saveModel(model));
  const actual = restored.predict(test);
  assert.deepEqual(actual, model.predict(test));
  const maxError = Math.max(
    ...actual.map((value, i) => Math.abs(value - predictions[i])),
  );
  const result = restored.score(test, truth);
  console.log({
    name,
    rows: train.length + test.length,
    heldOut: test.length,
    maxError,
    score: result,
  });
  assert.ok(
    maxError <= (classifier ? 0 : 1e-8) && Math.abs(result - score) < 1e-10,
  );
}
