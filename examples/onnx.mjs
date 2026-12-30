import assert from "node:assert/strict";
import { tableFromArrays } from "arrow-typescript";
import {
  createSession,
  createTableFeeds,
  encodeModel,
  modelFromJson,
} from "onnx-typescript";
import {
  LogisticRegression,
  NamedPredictor,
  Pipeline,
  SimpleImputer,
  StandardScaler,
  toOnnxJson,
} from "sklearn-typescript";

const predictor = new NamedPredictor(
  new Pipeline(
    [new SimpleImputer(), new StandardScaler()],
    new LogisticRegression(),
  ),
  ["distance", "stops"],
).fit(
  [
    { distance: 1, stops: 1 },
    { distance: 2, stops: 2 },
    { distance: 6, stops: 3 },
    { distance: 8, stops: 5 },
  ],
  ["early", "early", "late", "late"],
);

const bytes = encodeModel(modelFromJson(toOnnxJson(predictor)));
const session = createSession(bytes);
const feeds = createTableFeeds(bytes, { nulls: "nan" });
const deliveries = tableFromArrays({
  id: [9007199254740993n, 9007199254740994n],
  stops: [1, 5],
  distance: [null, 7],
});
const { label, probabilities } = session.run(feeds(deliveries));
assert.deepEqual([...label.data], predictor.predict(deliveries));
const expected = predictor.predictProba(deliveries).flat();
assert.equal(probabilities.data.length, expected.length);
expected.forEach((p, i) =>
  assert.ok(Math.abs(p - probabilities.data[i]) < 1e-12),
);
console.log([...label.data]);
