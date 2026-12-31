import test from "node:test";
import assert from "node:assert/strict";
import {
  KNeighborsClassifier,
  KNeighborsRegressor,
  NearestNeighbors,
  loadModel,
  saveModel,
} from "sklearn-typescript";

const max = Number.MAX_VALUE;

test("neighbor regression retains small residuals across cancellation and overflow", () => {
  for (const weights of ["uniform", "distance"]) {
    for (const targets of [
      [1e16, 1, -1e16],
      [1, -1e16, 1e16],
      [max, max, 1, -max, -max],
    ]) {
      const model = new KNeighborsRegressor({
        weights,
        nNeighbors: targets.length,
      }).fit(
        targets.map(() => [1]),
        targets,
      );
      assert.deepEqual(model.predict([[0], [1]]), [
        1 / targets.length,
        1 / targets.length,
      ]);
    }
  }
});

test("distance-weighted regression compensates unequal contributions", () => {
  const model = new KNeighborsRegressor({
    nNeighbors: 3,
    weights: "distance",
  }).fit([[1], [2], [4]], [1e16, 2, -4e16]);
  // The weighted terms are 1e16, 1 and -1e16, with total weight 7/4.
  assert.deepEqual(model.predict([[0]]), [4 / 7]);
  assert.deepEqual(loadModel(saveModel(model)).predict([[0]]), [4 / 7]);
});

test("averaging cannot push a constant prediction outside the target range", () => {
  for (const weights of ["uniform", "distance"]) {
    for (const target of [max, -max, 0.1]) {
      const model = new KNeighborsRegressor({ weights, nNeighbors: 5 });
      model.fit([[1], [2], [3], [4], [5]], Array(5).fill(target));
      assert.deepEqual(model.predict([[0], [1]]), [target, target]);
    }
  }
});

test("a tiny relative weight can still have a representable contribution", () => {
  const model = new KNeighborsRegressor({
    weights: "distance",
    nNeighbors: 2,
  });
  for (const far of [2 ** 700, 2 ** 1023]) {
    const near = 2 ** -700;
    model.fit([[near], [far]], [0, far]);
    assert.deepEqual(model.predict([[0], [near]]), [near, 0]);
  }
  model.fit(
    [
      [0, 0],
      [max, max],
    ],
    [0, max],
  );
  const [prediction] = model.predict([[1e-100, 1e-100]]);
  assert.ok(Math.abs(prediction / 1e-100 - 1) < 1e-14);
});

test("overflow ranking respects the selected metric across multiple features", () => {
  const x = [
    [max, max, 0],
    [0.9 * max, 0.9 * max, 0.4 * max],
  ];
  const query = [[0, 0, 0]];
  const l1 = new NearestNeighbors({ metric: "manhattan" }).fit(x);
  const l2 = new NearestNeighbors({ metric: "euclidean" }).fit(x);
  assert.deepEqual(l1.kneighbors(query, 1).indices, [[0]]);
  assert.deepEqual(l2.kneighbors(query, 1).indices, [[1]]);
});

for (const metric of ["euclidean", "manhattan"]) {
  test(
    metric + " ranks overflowing distances and keeps true ties stable",
    () => {
      const samples = Array.from({ length: 40 }, (_, i) => [
        i < 20 ? max : max / 2,
      ]);
      const model = new NearestNeighbors({ metric }).fit(samples);
      for (const k of [1, 16, 17, 40]) {
        const result = model.kneighbors([[-max]], k);
        assert.deepEqual(
          result.indices[0],
          Array.from({ length: k }, (_, i) => (i + 20) % 40),
        );
        assert.deepEqual(result.distances[0], Array(k).fill(Infinity));
      }
    },
  );

  test(
    metric + " weights neighbors even when the reported distance overflows",
    () => {
      const options = { metric, nNeighbors: 2, weights: "distance" };
      const x = [[max], [max / 2]];
      const classifier = new KNeighborsClassifier(options).fit(x, ["a", "b"]);
      const regressor = new KNeighborsRegressor(options).fit(x, [0, 7]);
      // Distances are 2 and 1.5 times max, so the weights are in ratio 3:4.
      assert.deepEqual(classifier.predict([[-max]]), ["b"]);
      assert.deepEqual(classifier.predictProba([[-max]]), [[3 / 7, 4 / 7]]);
      assert.deepEqual(regressor.predict([[-max]]), [4]);

      const mixed = new KNeighborsRegressor({ ...options, nNeighbors: 3 }).fit(
        [[max], [0], [max / 2]],
        [13, 0, 0],
      );
      assert.deepEqual(mixed.kneighbors([[-max]]), {
        indices: [[1, 2, 0]],
        distances: [[max, Infinity, Infinity]],
      });
      assert.ok(Math.abs(mixed.predict([[-max]])[0] - 3) < 1e-14);
    },
  );

  test(metric + " preserves tiny distances alongside overflowing ones", () => {
    const t = Number.MIN_VALUE;
    const model = new KNeighborsRegressor({
      metric,
      nNeighbors: 3,
      weights: "distance",
    }).fit(
      [
        [2 * t, 0],
        [t, 0],
        [max, max],
      ],
      [0, 9, 10],
    );
    assert.deepEqual(model.kneighbors([[0, 0]]), {
      indices: [[1, 0, 2]],
      distances: [[t, 2 * t, Infinity]],
    });
    assert.deepEqual(
      model.predict([
        [0, 0],
        [t, 0],
      ]),
      [6, 9],
    );
  });
}
