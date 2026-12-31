import test from "node:test";
import assert from "node:assert/strict";
import {
  StandardScaler,
  RobustScaler,
  MinMaxScaler,
  SimpleImputer,
  Pipeline,
  KMeans,
  KNeighborsClassifier,
  saveModel,
  loadModel,
  loadPredictor,
} from "sklearn-typescript";

function close(actual, expected) {
  assert.ok(
    Number.isFinite(actual) &&
      Math.abs(actual - expected) <= Math.abs(expected) * 1e-12,
    actual + " != " + expected,
  );
}

test("mean imputation keeps the small remainder when large observations cancel", () => {
  for (const x of [
    [1e16, -1e16, 3],
    [1e16, 3, -1e16],
    [3, 1e16, -1e16],
    [1e308, 1e308, 5, -1e308, -1e308],
  ]) {
    const model = new SimpleImputer().fit(x.map((v) => [v]));
    close(model.statistics_[0], 1);
    close(loadModel(saveModel(model)).transform([[null]])[0][0], 1);
  }
  const model = new SimpleImputer().fit([[0.1], [0.1], [0.1]]);
  assert.equal(model.statistics_[0], 0.1);
});

test("standard scaling corrects variance around a rounded large mean", () => {
  const x = [[1e12], [1e12 + 0.001], [1e12 + 0.0025]];
  const m = new StandardScaler().fit(x);
  const expected = [
    -1.094994592632647, -0.1216660658480719, 1.3383267243287909,
  ];
  for (const fitted of [m, loadModel(saveModel(m))]) {
    close(fitted.var_[0], 1.006656222873264e-6);
    close(fitted.scale_[0], 0.0010033225916290653);
    const z = fitted.transform(x);
    z.forEach(([v], i) => close(v, expected[i]));
    assert.deepEqual(fitted.inverseTransform(z), x);
  }
});

test("robust scaling treats tiny interquartile ranges as constant", () => {
  const e = Number.EPSILON;
  const x = [
    [0, 0, 0],
    [e, 9 * e, 10 * e],
    [2 * e, 18 * e, 20 * e],
  ];
  const scaler = new RobustScaler().fit(x);
  assert.deepEqual(scaler.scale_, [1, 1, 10 * e]);
  assert.deepEqual(scaler.transform(x), [
    [-e, -9 * e, -1],
    [0, 0, 0],
    [e, 9 * e, 1],
  ]);
  assert.deepEqual(scaler.inverseTransform(scaler.transform(x)), x);
});

test("a nearly constant feature keeps its weight after a classifier round trip", () => {
  const x = [
    [0, 0],
    [1e-16, 10],
    [2e-16, 20],
  ];
  const p = new Pipeline(
    [new RobustScaler()],
    new KNeighborsClassifier({ nNeighbors: 1 }),
  ).fit(x, ["a", "b", "c"]);
  const rows = [
    [2e-16, 1],
    [0, 19],
  ];
  for (const model of [p, loadPredictor(saveModel(p))]) {
    assert.deepEqual(model.predict(rows), ["a", "c"]);
    assert.deepEqual(model.predictProba(rows), [
      [1, 0, 0],
      [0, 0, 1],
    ]);
  }
});

test("opposite finite endpoints give a finite robust median and interquartile range", () => {
  const x = [[-1e308], [1e308]];
  const scaler = new RobustScaler().fit(x);
  assert.equal(scaler.center_[0], 0);
  close(scaler.scale_[0], 1e308);
  const saved = loadModel(saveModel(scaler));
  saved.transform(x).forEach(([v], i) => close(v, 2 * i - 1));
});

test("min-max scaling preserves wide features, clipping and saved inverse transforms", () => {
  const x = [[-1e308], [0], [1e308]];
  for (const featureRange of [
    [0, 1],
    [-1, 1],
    [1, 3],
  ]) {
    const fitted = new MinMaxScaler({ featureRange, clip: true }).fit(x);
    assert.ok(fitted.scale_[0] > 0);
    const [lo, hi] = featureRange;
    for (const m of [fitted, loadModel(saveModel(fitted))]) {
      const z = m.transform(x);
      const expected = [lo, (lo + hi) / 2, hi];
      z.forEach(([v], i) => close(v, expected[i]));
      m.inverseTransform(z).forEach(([v], i) =>
        assert.ok(Math.abs(v - x[i][0]) <= 1e294),
      );
      assert.deepEqual(m.transform([[-Number.MAX_VALUE], [Number.MAX_VALUE]]), [
        [lo],
        [hi],
      ]);
    }
  }
});

test("unrepresentable min-max scales leave a fitted transformer usable", () => {
  const m = new MinMaxScaler({ featureRange: [0, Number.MIN_VALUE] }).fit([
    [0],
    [1],
  ]);
  assert.throws(() => m.fit([[-1e308], [1e308]]), /scale/);
  assert.deepEqual(m.transform([[0], [1]]), [[0], [Number.MIN_VALUE]]);
  assert.deepEqual(loadModel(saveModel(m)).dataMax_, [1]);
  const wide = new MinMaxScaler({ featureRange: [-1e308, 1e308] });
  assert.throws(() => wide.fit([[0], [0]]), /scale/);
  const x = [[-2], [0], [2]];
  assert.deepEqual(wide.fitTransform(x), [[-1e308], [0], [1e308]]);
  assert.deepEqual(wide.inverseTransform(wide.transform(x)), x);
});

test("K-means preserves short intervals on a large timestamp offset", () => {
  for (const base of [1.7e15, -1.7e15]) {
    const x = Array.from({ length: 100 }, (_, i) => [base + (i % 4)]);
    const init = [Object.freeze([base]), Object.freeze([base + 3])];
    const model = new KMeans({ nClusters: 2, init }).fit(x);
    const expected = x.map((_, i) => Number(i % 4 >= 2));
    for (const m of [model, loadModel(saveModel(model))]) {
      assert.deepEqual(m.clusterCenters_, [[base + 0.5], [base + 2.5]]);
      assert.deepEqual(m.labels_, expected);
      assert.deepEqual(m.predict(x), expected);
      assert.equal(m.inertia_, 25);
      assert.equal(m.score(x), -25);
    }
  }
});

test("K-means++ converges immediately when the seeds match both distinct rows", () => {
  const rows = [Object.freeze([1.7e15 + 1]), Object.freeze([1.7e15 + 3])];
  const x = Array.from({ length: 200 }, (_, i) => rows[i % 2]);
  const model = new KMeans({ nClusters: 2, randomState: 42 }).fit(x);
  assert.equal(model.nIter_, 1);
  assert.equal(model.inertia_, 0);
  assert.deepEqual(model.clusterCenters_, rows);
});

test("relocating a distant sample preserves the mean of the remaining rows", () => {
  const x = [[1e20], [2], [4]];
  const model = new KMeans({
    nClusters: 2,
    init: [[0], [0]],
    maxIter: 1,
  }).fit(x);
  assert.deepEqual(model.clusterCenters_, [[3], [1e20]]);
  assert.deepEqual(model.labels_, [1, 0, 0]);
  assert.equal(model.inertia_, 2);
});

test("the last assignment uses the rounded centers that will be saved", () => {
  const base = 2 ** 52;
  const x = [0, 1, 2, 3].map((v) => [base + v]);
  const model = new KMeans({
    nClusters: 2,
    init: [[base + 3], [base]],
    maxIter: 1,
  }).fit(x);
  // Both half-integer centers round down. The second row now ties.
  assert.deepEqual(model.clusterCenters_, [[base + 2], [base]]);
  assert.deepEqual(model.labels_, [1, 0, 0, 0]);
  const restored = loadModel(saveModel(model));
  assert.deepEqual(restored.predict(x), model.labels_);
  assert.equal(-restored.score(x), model.inertia_);
});
