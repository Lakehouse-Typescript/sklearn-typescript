import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as sk from "../dist/index.js";
import { compare } from "../reference/compare.mjs";

const x = [
  [0, 1],
  [1, 0],
  [0, 2],
  [2, 0],
  [0, 3],
  [3, 0],
];
const y = ["a", "b", "a", "b", "a", "b"];
const target = [1, 2, 2, 4, 3, 6];
const mixed = [
  [null, "red", 1],
  [1, "blue", 2],
  [3, "red", 1],
  [4, "blue", 2],
];
const columns = () =>
  new sk.ColumnTransformer(
    [
      {
        columns: [0],
        transformer: new sk.TransformerPipeline([
          new sk.SimpleImputer(),
          new sk.StandardScaler(),
        ]),
      },
      {
        columns: [1],
        transformer: new sk.OneHotEncoder({ handleUnknown: "ignore" }),
      },
    ],
    { remainder: "passthrough" },
  );
const pipeline = () =>
  new sk.Pipeline([columns()], new sk.LogisticRegression());

test("recorded scikit-learn cases", () => {
  const result = compare(
    JSON.parse(
      readFileSync(new URL("../reference/cases.json", import.meta.url)),
    ),
  );
  assert.equal(result.seeds, 2);
  assert.equal(result.checks, 70);
});

test("mixed columns, missing values and unknown categories stay aligned", () => {
  const model = pipeline().fit(mixed, y.slice(0, 4));
  assert.deepEqual(model.predict(mixed), y.slice(0, 4));
  assert.deepEqual(model.transform([[null, "green", 7]]), [[0, 0, 0, 7]]);
  assert.deepEqual(model.classes_, ["a", "b"]);
  assert.deepEqual(model.clone().steps_, undefined);
});
test("refit replaces learned state and failed refit preserves the last complete pipeline", () => {
  const m = pipeline().fit(mixed, y.slice(0, 4));
  assert.throws(() => m.fit(mixed, [0, 0, 0, 0]));
  assert.deepEqual(m.predict(mixed), y.slice(0, 4));
  m.fit(mixed, [true, false, true, false]);
  assert.deepEqual(m.classes_, [false, true]);
  assert.throws(() => m.predict([[1, "red"]]), /features/);
  assert.throws(() => m.clone().predict(mixed), sk.NotFittedError);
});
test("cross validation fits transformers only on training data", () => {
  const seen = [];
  class Audit extends sk.StandardScaler {
    clone() {
      return new Audit();
    }
    fit(data) {
      seen.push(data.map((row) => row[0]));
      return super.fit(data);
    }
  }
  const pipeline = new sk.Pipeline([new Audit()], new sk.LinearRegression());
  const pred = sk.crossValPredict(
    pipeline,
    [[1], [2], [3], [100]],
    [2, 4, 6, 200],
    { cv: 2 },
  );
  assert.deepEqual(seen, [
    [3, 100],
    [1, 2],
  ]);
  assert.ok(pred.every((v, i) => Math.abs(v - [2, 4, 6, 200][i]) < 1e-10));
  assert.equal(pipeline.estimator_, undefined);
});
test("grid search reuses the folds and refits the winner on the full data", () => {
  let calls = 0;
  const cv = {
    split(x) {
      calls++;
      return new sk.KFold({ nSplits: 3 }).split(x);
    },
  };
  const m = new sk.GridSearchCV(
    ({ alpha }) => new sk.Ridge({ alpha }),
    { alpha: [100, 0, 1] },
    { cv },
  ).fit(x, target);
  assert.equal(calls, 1);
  assert.equal(m.bestParams_.alpha, 0);
  assert.equal(m.bestScore_, 1);
  assert.equal(m.cvResults_.length, 3);
  assert.equal(m.bestEstimator_.score(x, target), 1);
  assert.deepEqual(sk.parameterGrid({ x: [0, 1], y: [2, 3] }), [
    { x: 0, y: 2 },
    { x: 0, y: 3 },
    { x: 1, y: 2 },
    { x: 1, y: 3 },
  ]);
  assert.throws(() => sk.parameterGrid({ x: [] }));
});
test("split boundaries and out-of-fold constraints", () => {
  const chronological = sk.trainTestSplit(x, y, {
    shuffle: false,
    testSize: 2,
  });
  assert.deepEqual(chronological.testIndices, [4, 5]);
  const cv = new sk.TimeSeriesSplit({
    nSplits: 2,
    gap: 1,
    testSize: 1,
    maxTrainSize: 2,
  });
  assert.deepEqual(cv.split(x), [
    { train: [1, 2], test: [4] },
    { train: [2, 3], test: [5] },
  ]);
  assert.throws(
    () => sk.crossValPredict(new sk.Ridge(), x, target, { cv }),
    /exactly one/,
  );
  assert.throws(
    () =>
      sk.crossValScore(new sk.Ridge(), x, target, {
        cv: { split: () => [{ train: [1], test: [1] }] },
      }),
    /overlapping/,
  );
  assert.throws(() =>
    sk.trainTestSplit(x, y, { shuffle: false, stratify: true }),
  );
  assert.throws(() => sk.trainTestSplit(x, y, { testSize: 6 }));
  assert.throws(() => new sk.StratifiedKFold({ nSplits: 4 }).split(x, y));
  assert.throws(() => new sk.KFold({ randomState: 7 }).split(x));
  assert.deepEqual(
    sk.crossValScore(new sk.KNeighborsClassifier({ nNeighbors: 1 }), x, y, {
      cv: 3,
    }),
    [1, 1, 1],
  );
});
test("versioned persistence handles nested transformers and refitting", () => {
  const model = pipeline().fit(mixed, y.slice(0, 4));
  const json = sk.saveModel(model),
    restored = sk.loadPredictor(json);
  assert.deepEqual(restored.predictProba(mixed), model.predictProba(mixed));
  assert.deepEqual(restored.transform(mixed), model.transform(mixed));
  assert.equal(sk.saveModel(restored), json);
  assert.deepEqual(
    restored.clone().fit(mixed, y.slice(0, 4)).predict(mixed),
    y.slice(0, 4),
  );
});
test("regression predictions use fitted coefficients with optional SVD diagnostics", () => {
  for (const type of ["LinearRegression", "Ridge"]) {
    const model = {
      type,
      nFeaturesIn_: 2,
      options: { fitIntercept: true },
      coef_: [2, -1],
      intercept_: 3,
    };
    const encoded = (fields) =>
      JSON.stringify({
        format: "sklearn-typescript",
        version: 1,
        model: { ...model, ...fields },
      });
    const fitted = sk.loadPredictor(encoded());
    assert.equal(fitted.task, "regression");
    assert.deepEqual(fitted.predict([[4, 1]]), [10]);
    assert.deepEqual(
      sk.loadModel(sk.saveModel(fitted)).predict([[4, 1]]),
      [10],
    );
    assert.throws(() => sk.loadModel(encoded({ rank_: 2 })));
    assert.throws(() => sk.loadModel(encoded({ singular_: [2, 1] })));
  }
});
test("reject invalid format, dimensions, fitted state and unknown estimators", () => {
  assert.throws(() => sk.saveModel(new sk.Ridge()), sk.NotFittedError);
  assert.throws(() => sk.loadModel("{}"), /format/);
  const data = JSON.parse(sk.saveModel(new sk.Ridge().fit(x, target)));
  const broken = (updates) =>
    JSON.stringify({ ...data, model: { ...data.model, ...updates } });
  for (const v of [
    { type: "__proto__" },
    { type: "constructor" },
    { coef_: [0] },
    { intercept_: null },
    { nFeaturesIn_: -1 },
  ])
    assert.throws(() => sk.loadModel(broken(v)));
  assert.deepEqual(
    sk.loadModel(broken({ predict: 42 })).predict(x),
    sk.loadModel(JSON.stringify(data)).predict(x),
  );
  assert.throws(() => sk.loadPredictor(sk.saveModel(new sk.PCA().fit(x))));
});
const classifiers = [
  new sk.LogisticRegression(),
  new sk.GaussianNB(),
  new sk.KNeighborsClassifier({ nNeighbors: 2 }),
  new sk.DecisionTreeClassifier({ randomState: 7 }),
  new sk.RandomForestClassifier({ randomState: 4, nEstimators: 15 }),
];
const regressors = [
  new sk.ElasticNet(),
  new sk.Lasso(),
  new sk.LinearRegression(),
  new sk.Ridge(),
  new sk.KNeighborsRegressor({ nNeighbors: 2 }),
  new sk.DecisionTreeRegressor({ randomState: 7 }),
  new sk.RandomForestRegressor({ randomState: 4, nEstimators: 15 }),
];
for (const m of [...classifiers, ...regressors]) {
  test(m.constructor.name + " fit, clone, predict and restore", () => {
    const labels = m.task === "classification" ? y : target;
    assert.throws(() => m.predict(x), sk.NotFittedError);
    assert.equal(m.fit(x, labels), m);
    const before = m.predict(x);
    const copy = sk.loadModel(sk.saveModel(m));
    assert.deepEqual(copy.predict(x), before);
    assert.deepEqual(copy.clone().fit(x, labels).predict(x), before);
    assert.equal(copy.score(x, labels), m.score(x, labels));
    if (m.predictProba) {
      assert.deepEqual(copy.predictProba(x), m.predictProba(x));
      for (const row of m.predictProba(x))
        assert.ok(Math.abs(row[0] + row[1] - 1) < 1e-13);
    }
    assert.throws(() => m.predict([[1]]));
    assert.throws(() => m.fit(x, []));
    assert.throws(() =>
      m.fit(
        [
          [0, 1],
          [NaN, 1],
        ],
        labels.slice(0, 2),
      ),
    );
    assert.throws(() => m.fit([[1], [1, 1]], labels.slice(0, 2)));
    assert.deepEqual(m.predict(x), before);
  });
}
for (const t of [
  new sk.RobustScaler(),
  new sk.Normalizer(),
  new sk.PCA(),
  new sk.StandardScaler(),
  new sk.MinMaxScaler(),
  new sk.SimpleImputer(),
  new sk.PolynomialFeatures(),
  new sk.OneHotEncoder(),
  new sk.KMeans({ nClusters: 2, randomState: 42 }),
]) {
  test(t.constructor.name + " transformer persistence", () => {
    assert.throws(() => t.transform(x), sk.NotFittedError);
    const expected = t.fitTransform(x);
    const copy = sk.loadModel(sk.saveModel(t));
    assert.deepEqual(copy.transform(x), expected);
    assert.throws(() => copy.transform([[1]]));
  });
}

test("explicit stratification and expanding windows preserve indexes", () => {
  const rows = Array.from({ length: 12 }, (_, i) => [i]);
  const groups = rows.map(([i]) => i % 2);
  const split = sk.trainTestSplit(
    rows,
    rows.map(([i]) => i),
    { stratify: groups, testSize: 4, randomState: 3 },
  );
  assert.equal(split.yTest.filter((i) => i % 2 === 0).length, 2);
  const folds = new sk.TimeSeriesSplit().split(rows);
  assert.equal(folds.length, 5);
  assert.deepEqual(folds[0], { train: [0, 1], test: [2, 3] });
  assert.equal(folds.at(-1).train.length, 10);
});

test("nested multiclass pipeline round trips and passthrough keeps column order", () => {
  const prep = new sk.ColumnTransformer([
    { columns: [1, 0], transformer: "passthrough" },
  ]);
  const inner = new sk.Pipeline(
    [new sk.StandardScaler()],
    new sk.LogisticRegression(),
  );
  const model = new sk.Pipeline([prep], inner).fit(x, [0, 1, 2, 0, 1, 2]);
  assert.deepEqual(
    model.transform(x),
    x.map(([a, b]) => [b, a]),
  );
  const copy = sk.loadModel(sk.saveModel(model));
  assert.deepEqual(copy.predictProba(x), model.predictProba(x));
  assert.equal(copy.classes_.length, 3);
});
