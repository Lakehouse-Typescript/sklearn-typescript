import test from "node:test";
import assert from "node:assert/strict";
import { KMeans, loadModel, saveModel } from "sklearn-typescript";

test("KMeans preserves a small mean when positive and negative values cancel", () => {
  for (const values of [
    [1e16, -1e16, 3],
    [3, 1e16, -1e16],
  ]) {
    const x = values.map((v) => [v]);
    const model = new KMeans({ nClusters: 1, randomState: 0 }).fit(x);
    assert.deepEqual(model.clusterCenters_, [[1]]);
  }
});

test("KMeans keeps small distances distinct even when their squares round to zero", () => {
  const unit = 2 ** -700;
  const x = [0, 2, 10, 12].map((v) => [v * unit]);
  const init = [x[0], x[2]];
  const model = new KMeans({ nClusters: 2, init }).fit(x);
  for (const m of [model, loadModel(saveModel(model))]) {
    assert.deepEqual(m.clusterCenters_, [[unit], [11 * unit]]);
    assert.deepEqual(m.labels_, [0, 0, 1, 1]);
    assert.deepEqual(m.predict(x), m.labels_);
    assert.deepEqual(m.predict([[6 * unit], [7 * unit]]), [0, 1]);
    assert.equal(m.inertia_, 0);
    assert.equal(m.score(x), -m.inertia_);
  }
});

test("KMeans accumulates tiny residuals before rounding the total error", () => {
  const d = 2 ** -538;
  const x = [[d], [-d], [d], [-d]];
  const model = new KMeans({ nClusters: 1, randomState: 0 }).fit(x);
  assert.equal(model.inertia_, Number.MIN_VALUE);
  assert.equal(model.score(x), -Number.MIN_VALUE);
});

test("KMeans keeps the first center on multivariate distance ties at any scale", () => {
  for (const d of [2 ** -690, 1, 2 ** 700]) {
    const x = [
      [d, d, 6 * d],
      [d, 6 * d, d],
    ];
    const model = new KMeans({ nClusters: 2, init: x }).fit(x);
    const query = [[0, 0, 0]];
    const [[first, second]] = model.transform(query);
    assert.equal(first, second);
    assert.deepEqual(model.predict(query), [0]);
  }
});

test("KMeans can seed widely separated clusters with finite within-cluster error", () => {
  const big = 2 ** 700;
  const x = [
    [-big, 0],
    [-big, 2],
    [big, 0],
    [big, 2],
  ];
  const model = new KMeans({ nClusters: 2, randomState: 0 }).fit(x);
  assert.equal(model.inertia_, 4);
  assert.equal(model.score(x), -4);
  assert.deepEqual(model.predict(x), model.labels_);
  assert.deepEqual(
    model.predict([
      [-big / 2, 1],
      [big / 2, 1],
    ]),
    [model.labels_[0], model.labels_[2]],
  );
});

test("KMeans keeps finite centers and leaves the previous fit usable on overflow", () => {
  const x = [[Number.MAX_VALUE], [Number.MAX_VALUE]];
  const model = new KMeans({ nClusters: 1, randomState: 0 }).fit(x);
  assert.deepEqual(model.clusterCenters_, [x[0]]);
  assert.equal(model.inertia_, 0);
  assert.throws(() => model.fit([[-1e200], [1e200]]), /inertia/);
  assert.deepEqual(loadModel(saveModel(model)).transform(x), [[0], [0]]);
});
