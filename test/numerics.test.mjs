import test from "node:test";
import assert from "node:assert/strict";
import * as sk from "../dist/index.js";

test("accuracy validates labels without building a class vocabulary", () => {
  const ids = Array.from({ length: 10000 }, (_, i) => 10000 - i);
  const predicted = ids.slice();
  predicted[31] = -1;
  assert.equal(sk.accuracyScore(ids, predicted), 0.9999);
  assert.equal(sk.accuracyScore([true, false], [false, false]), 0.5);
  assert.throws(() => sk.accuracyScore(["1"], [1]));
  assert.throws(() => sk.accuracyScore([1], [NaN]));
  assert.throws(() => sk.accuracyScore([], []));
  assert.throws(() => sk.accuracyScore([1], [1, 2]));
});

function close(actual, expected, tolerance = 1e-10) {
  if (Array.isArray(expected)) {
    assert.equal(actual.length, expected.length);
    expected.forEach((value, i) => close(actual[i], value, tolerance));
  } else
    assert.ok(
      Math.abs(actual - expected) <=
        tolerance * Math.max(1, Math.abs(expected)),
      actual + " differs from " + expected,
    );
}
test("regression scores retain their units across extreme scales", () => {
  for (const [a, b] of [
    [1, 1 + Number.EPSILON],
    [Number.MAX_VALUE, Number.MAX_VALUE - 2 ** 971],
    [0, Number.MIN_VALUE],
  ]) {
    assert.equal(sk.r2Score([a, b], [a, a]), -1);
    assert.equal(sk.r2Score([a, b], [b, b]), -1);
  }
  for (const scale of [1e-200, 1e200, Number.MAX_VALUE]) {
    const y = [scale, -scale];
    assert.equal(sk.rootMeanSquaredError(y, [0, 0]), scale);
    assert.equal(sk.r2Score(y, [0, 0]), 0);
    assert.equal(sk.r2Score(y, [-scale, scale]), -3);
    assert.equal(sk.r2Score(y, y), 1);
  }
  const y = [1.5e154, 0];
  close(sk.meanSquaredError(y, [0, 0]), 1.125e308);
  assert.equal(sk.meanAbsoluteError([1e308, 0], [-1e308, 0]), 1e308);
  assert.equal(
    sk.rootMeanSquaredError([1e308, 0, 0, 0], [-1e308, 0, 0, 0]),
    1e308,
  );
});
test("rank-one, wide and square matrices return the minimum norm solution", () => {
  for (const [n, p] of [
    [5, 50],
    [10, 10],
    [20, 10],
    [50, 50],
  ]) {
    const x = Array.from({ length: n }, (_, i) =>
      Array.from({ length: p }, (_, j) => (i + 3) * ((j % 2) + 1)),
    );
    const y = x.map((row) => row[0]);
    const m = new sk.LinearRegression().fit(x, y);
    assert.equal(m.rank_, 1);
    close(m.predict(x), y);
    close(
      m.coef_,
      x[0].map((v) => v / 3 / (p * 2.5)),
    );
    const pca = new sk.PCA().fit(x);
    close(pca.inverseTransform(pca.transform(x)), x);
  }
});
test("scaling and centered decompositions leave shared input rows intact", () => {
  const first = Object.freeze([4, 1, -3]);
  const x = Object.freeze([
    first,
    Object.freeze([7, 2, 3]),
    Object.freeze([3, 9, 1]),
    first,
  ]);
  const y = x.map(([a, b, c]) => 1 + 2 * a + b - c);
  const scaler = new sk.StandardScaler().fit(x);
  close(scaler.inverseTransform(scaler.transform(x)), x);
  const model = new sk.LinearRegression().fit(x, y);
  close(model.predict(x), y);
  assert.equal(model.rank_, 2);
  for (const samples of [x, x.slice(0, 2)]) {
    const pca = new sk.PCA().fit(samples);
    close(pca.inverseTransform(pca.transform(samples)), samples);
  }
  const origin = new sk.LinearRegression({ fitIntercept: false }).fit(x, y);
  close(origin.predict(x), y);
  assert.equal(origin.intercept_, 0);
});
test("linear regression supports tiny and large independent scales", () => {
  for (const factor of [1e-200, 1e200]) {
    const fit = new sk.LinearRegression({ fitIntercept: false }).fit(
      [
        [factor, 0],
        [0, factor],
      ],
      [factor, 2 * factor],
    );
    close(fit.coef_, [1, 2]);
  }
});
test("whitening, variance selection and constant features", () => {
  const x = [
    [1, 2, 1],
    [3, 2, 4],
    [2, 2, 3],
    [4, 2, 5],
  ];
  const pca = new sk.PCA({ nComponents: 2, whiten: true }).fit(x);
  const projected = pca.transform(x);
  for (const j of [0, 1])
    close(projected.reduce((s, r) => s + r[j] ** 2, 0) / 3, 1);
  close(pca.inverseTransform(projected), x);
  assert.equal(new sk.PCA({ nComponents: 0.9 }).fit(x).components_.length, 1);
  assert.throws(() => new sk.PCA({ nComponents: 4 }).fit(x));
  assert.throws(() => new sk.PCA().fit([[1]]));
});
test("coordinate descent zeros weak features and honors positive coefficients", () => {
  const x = [
      [1, 0],
      [2, 0],
      [3, 0],
      [4, 0],
    ],
    y = [-2, -4, -6, -8];
  const lasso = new sk.Lasso({ alpha: 0.1 }).fit(x, y);
  close(lasso.coef_, [-1.92, 0]);
  close(
    new sk.ElasticNet({ alpha: 0.1, positive: true }).fit(x, y).coef_,
    [0, 0],
  );
  assert.equal(lasso.converged_, true);
  assert.throws(() => new sk.ElasticNet({ l1Ratio: 2 }).fit(x, y));
});
test("balanced logistic weights, confidence, class ordering and convergence", () => {
  const x = [[0], [0], [0], [0]],
    y = ["a", "z", "z", "z"];
  const m = new sk.LogisticRegression({ classWeight: "balanced" }).fit(x, y);
  close(m.predictProba([[0]]), [[0.5, 0.5]]);
  assert.deepEqual(m.predict([[0]]), ["a"]);
  close(
    new sk.LogisticRegression().fit(x, y).predictProba([[0]]),
    [[0.25, 0.75]],
    1e-7,
  );
  const a = [[1], [2], [3], [4], [5], [6]],
    b = [2, 2, 1, 1, 0, 0];
  const m1 = new sk.LogisticRegression({ alpha: 0.5 }).fit(a, b);
  const m2 = new sk.LogisticRegression({ C: 2 }).fit(a, b);
  assert.deepEqual(m1.classes_, [0, 1, 2]);
  assert.ok(m1.converged_);
  close(m1.predictProba(a), m2.predictProba(a));
  close(m1.predictProba([[1e10]]), [[1, 0, 0]]);
  assert.equal(
    new sk.LogisticRegression({ maxIter: 1 }).fit(a, b).converged_,
    false,
  );
  for (const options of [
    { C: 0 },
    { C: 1, alpha: 1 },
    { alpha: -1 },
    { maxIter: 0 },
  ])
    assert.throws(() => new sk.LogisticRegression(options).fit(a, b));
  assert.throws(() => new sk.LogisticRegression().fit(a, [0, 0, 0, 0, 0, 0]));
});
test("neighbor regression averages finite targets before restoring their scale", () => {
  const big = Number.MAX_VALUE;
  for (const weights of ["uniform", "distance"]) {
    const model = new sk.KNeighborsRegressor({ nNeighbors: 3, weights });
    assert.deepEqual(model.fit([[1], [2], [3]], [big, big, big]).predict([[0]]), [big]);
    const fit = model.fit([[1], [1], [1]], [big, big, -big]);
    close(fit.predict([[1]]), [big / 3]);
  }
  const model = new sk.KNeighborsRegressor({nNeighbors: 2, weights: "distance"});
  close(model.fit([[1], [2]], [big, big / 2]).predict([[0]]), [(5 / 6) * big]);
});
test("distance weighting uses only exact matches and shares votes across ties", () => {
  const x = [[0], [0], [1], [2]],
    k = { nNeighbors: 3, weights: "distance" };
  close(
    new sk.KNeighborsClassifier(k)
      .fit(x, ["a", "b", "a", "a"])
      .predictProba([[0]]),
    [[0.5, 0.5]],
  );
  const reg = new sk.KNeighborsRegressor(k).fit(x, [2, 4, 10, 11]);
  x[0][0] = 100;
  close(reg.predict([[0]]), [3]);
  const index = new sk.NearestNeighbors({
    metric: "manhattan",
    nNeighbors: 1,
  }).fit([
    [2, 2],
    [0, 3],
  ]);
  assert.deepEqual(sk.loadModel(sk.saveModel(index)).kneighbors([[0, 0]]), {
    distances: [[3]],
    indices: [[1]],
  });
  assert.throws(() => index.kneighbors([[0, 0]], 3));
});
test("neighbor search and DBSCAN handle distances whose squares exceed the numeric range", () => {
  for (const scale of [1e-200, 1e200]) {
    const samples = [[3 * scale], [scale], [2 * scale]];
    const nearest = new sk.NearestNeighbors().fit(samples).kneighbors([[0]], 2);
    assert.deepEqual(nearest.indices, [[1, 2]]);
    close(
      nearest.distances[0].map((d) => d / scale),
      [1, 2],
    );
    const db = new sk.DBSCAN({ eps: scale / 2, minSamples: 1 });
    assert.deepEqual(db.fitPredict(samples), [0, 1, 2]);
  }
});
test("nearest neighbors preserve training order for ties across batches", () => {
  const samples = Array.from({ length: 93 }, (_, i) => [i % 7, (i * 5) % 11]);
  for (const metric of ["euclidean", "manhattan"]) {
    const model = new sk.NearestNeighbors({ metric }).fit(samples);
    const ranked = samples
      .map(([x, y], i) => ({
        i,
        d: metric === "manhattan" ? x + y : Math.sqrt(x * x + y * y),
      }))
      .sort((a, b) => a.d - b.d);
    for (const k of [1, 3, 16, 17, 47, 93]) {
      const best = ranked.slice(0, k);
      assert.deepEqual(model.kneighbors([[0, 0]], k), {
        indices: [best.map((p) => p.i)],
        distances: [best.map((p) => p.d)],
      });
    }
  }
});
test("nearest neighbors keep full rows through replacements and infinite ties", () => {
  const large = Number.MAX_VALUE;
  const samples = [[large], [large], [large], [large], [-large], [-large]];
  for (const metric of ["euclidean", "manhattan"]) {
    const model = new sk.NearestNeighbors({ metric }).fit(samples);
    assert.deepEqual(model.kneighbors([[-large], [large]], 3), {
      indices: [[4, 5, 0], [0, 1, 2]],
      distances: [[0, 0, Infinity], [0, 0, 0]],
    });
    const ordered = Array.from({ length: 100 }, (_, i) => [99 - i]);
    assert.deepEqual(model.fit(ordered).kneighbors([[0]], 5), {
      indices: [[99, 98, 97, 96, 95]],
      distances: [[0, 1, 2, 3, 4]],
    });
  }
});
test("regression splits retain unit differences on a large baseline", () => {
  for (const x of [
    [[0], [1], [2], [3]],
    // The first legal split skips repeated features and accumulates from the right.
    [[0], [0], [0], [0], [1], [2]],
  ]) {
    const y = x.map((_, i) => Number(i >= x.length - 2));
    const options = { maxDepth: 1, randomState: 0 };
    const original = new sk.DecisionTreeRegressor(options).fit(x, y);
    for (const [shift, unit] of [
      [1e8, 1],
      [-1e8, 1],
      [2 ** 50, 1],
      [2 ** 800, 2 ** 750],
      [2 ** -700, 2 ** -750],
    ]) {
      const shifted = y.map((v) => v * unit + shift);
      const model = new sk.DecisionTreeRegressor(options).fit(x, shifted);
      assert.equal(model.trees_[0].threshold, original.trees_[0].threshold);
      assert.deepEqual(model.predict(x), shifted);
      assert.equal(model.score(x, shifted), 1);
      assert.deepEqual(model.featureImportances_, [1]);
    }
  }
});

test("forest splits and leaf means retain bootstrap counts after a shift", () => {
  const x = Array.from({ length: 8 }, (_, i) => [i]);
  const shift = 1e10;
  const y = [0, 2, 1, 3, 9, 12, 10, 11].map((v) => shift + v);
  // Seed 0 draws rows 4, 3, 2, 0, 0, 2, 6, 1 from the training set.
  const model = new sk.RandomForestRegressor({
    nEstimators: 1,
    maxDepth: 1,
    randomState: 0,
  }).fit(x, y);
  assert.equal(model.trees_[0].threshold, 3.5);
  assert.deepEqual(model.predict([[0], [7]]), [shift + 7 / 6, shift + 9.5]);
});

test("forest predictions and importances preserve small variations across trees", () => {
  const x = Array.from({ length: 24 }, (_, i) => [i % 6, Math.floor(i / 6)]);
  const y = x.map(([a, b]) => 7 * a + b);
  const options = { nEstimators: 19, maxDepth: 4, randomState: 3 };
  const original = new sk.RandomForestRegressor(options).fit(x, y);
  const shift = 1e10;
  const model = new sk.RandomForestRegressor(options).fit(
    x,
    y.map((v) => v + shift),
  );
  close(model.featureImportances_, original.featureImportances_);
  const expected = original.predict(x);
  for (const [i, value] of model.predict(x).entries())
    assert.ok(Math.abs(value - shift - expected[i]) < 3e-6);
  const constant = 2 ** 50 + 1;
  model.fit(
    x,
    x.map(() => constant),
  );
  assert.deepEqual(model.predict([[1, 1]]), [constant]);
});

test("nonlinear XOR splits may have zero gain at the root", () => {
  const x = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ],
    y = [0, 1, 1, 0];
  const tree = new sk.DecisionTreeClassifier({ randomState: 4 }).fit(x, y);
  assert.deepEqual(tree.predict(x), y);
  close(
    tree.featureImportances_.reduce((a, b) => a + b),
    1,
  );
  const leaf = new sk.DecisionTreeClassifier({ minSamplesLeaf: 3 }).fit(x, y);
  close(leaf.predictProba([[1, 0]]), [[0.5, 0.5]]);
  assert.throws(() =>
    new sk.DecisionTreeRegressor({ maxFeatures: 4 }).fit(x, y),
  );
  assert.throws(() =>
    new sk.RandomForestRegressor({ nEstimators: 0 }).fit(x, y),
  );
  const constants = x.map((r) => [0, 1, ...r, 0]);
  assert.deepEqual(
    new sk.DecisionTreeClassifier({ randomState: 5, maxFeatures: 1 })
      .fit(constants, y)
      .predict(constants),
    y,
  );
});
test("K-means relocates empty clusters and handles duplicate samples", () => {
  const x = [[0], [1], [9], [10]];
  const model = new sk.KMeans({ nClusters: 2, init: [[0], [0]] }).fit(x);
  close(model.inertia_, 1);
  close(model.score(x), -1);
  assert.deepEqual(model.predict(x), model.labels_);
  const duplicate = new sk.KMeans({ nClusters: 3, randomState: 0 }).fit([
    [1],
    [1],
    [1],
  ]);
  assert.equal(duplicate.inertia_, 0);
  close(duplicate.clusterCenters_, [[1], [1], [1]]);
  assert.throws(() => new sk.KMeans({ nClusters: 5 }).fit(x));
  assert.throws(() => sk.silhouetteScore(x, [1, 1, 1, 1]));
});
test("DBSCAN keeps input cluster order, shared borders and exact radial checks", () => {
  const x = [
    [0, 0],
    [0, 1],
    [0, 1.5],
    [0, 1.5],
    [0, 1.5],
    [0, -1],
    [0, -1.5],
    [0, -1.5],
    [0, -1.5],
    [2, 1.5],
    [0, 12],
  ];
  const m = new sk.DBSCAN({ eps: 1, minSamples: 4 });
  assert.deepEqual(m.fitPredict(x), [0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1]);
  assert.deepEqual(m.coreSampleIndices_, [1, 2, 3, 4, 5, 6, 7, 8]);
  assert.deepEqual(m.components_, x.slice(1, 9));
  assert.deepEqual(
    new sk.DBSCAN({ eps: 1e16, minSamples: 2 }).fitPredict([
      [-1e16],
      [1],
      [4e16],
    ]),
    [0, 0, -1],
  );
  for (const eps of [1e-200, 1e200]) {
    assert.deepEqual(
      new sk.DBSCAN({ eps, minSamples: 2 }).fitPredict([
        [eps],
        [9 * eps],
        [0],
        [-eps],
      ]),
      [0, -1, 0, 0],
    );
  }
});
test("DBSCAN includes previously visited border points and leaves noise isolated", () => {
  const x = [[0], [1], [2], [10], [11], [12], [40]];
  const m = new sk.DBSCAN({ eps: 1, minSamples: 3 });
  assert.deepEqual(m.fitPredict(x), [0, 0, 0, 1, 1, 1, -1]);
  assert.deepEqual(sk.loadModel(sk.saveModel(m)).coreSampleIndices_, [1, 4]);
  assert.deepEqual(
    sk.loadModel(sk.saveModel(new sk.DBSCAN().fit(x))).components_,
    [],
  );
});
test("scalers are invertible on constant columns and normalization handles zeros", () => {
  const x = [
    [2, 1],
    [2, 4],
    [2, 6],
  ];
  for (const t of [
    new sk.StandardScaler(),
    new sk.MinMaxScaler({ featureRange: [-1, 1] }),
    new sk.RobustScaler(),
  ])
    close(t.inverseTransform(t.fitTransform(x)), x);
  close(new sk.MinMaxScaler({ clip: true }).fit(x).transform([[5, 20]]), [
    [1, 1],
  ]);
  close(
    new sk.Normalizer().fitTransform([
      [0, 0],
      [3, 4],
    ]),
    [
      [0, 0],
      [0.6, 0.8],
    ],
  );
  close(new sk.Normalizer({ norm: "l1" }).fitTransform([[-1, 3]]), [
    [-0.25, 0.75],
  ]);
  close(new sk.Normalizer({ norm: "max" }).fitTransform([[-1, 3]]), [
    [-1 / 3, 1],
  ]);
});
test("imputation statistics, category mapping and polynomial ordering", () => {
  const x = [[null], [NaN], [8], [6], [1], [1]];
  for (const [strategy, expected] of [
    ["mean", 4],
    ["median", 3.5],
    ["most_frequent", 1],
    ["constant", 42],
  ]) {
    const t = new sk.SimpleImputer({ strategy, fillValue: 42 }).fit(x);
    close(t.transform([[null], [NaN]]), [[expected], [expected]]);
  }
  assert.throws(() => new sk.SimpleImputer().fit([[null]]));
  const o = new sk.OneHotEncoder({ drop: "if_binary" }).fit([
    ["b", 1],
    ["a", 2],
    ["b", 3],
  ]);
  assert.deepEqual(o.getFeatureNamesOut(["color", "n"]), [
    "color_b",
    "n_1",
    "n_2",
    "n_3",
  ]);
  assert.deepEqual(o.transform([["b", 2]]), [[1, 0, 1, 0]]);
  assert.throws(() => o.transform([["c", 2]]));
  const label = new sk.LabelEncoder().fit(["z", "a", "a"]);
  assert.deepEqual(sk.loadModel(sk.saveModel(label)).inverseTransform([0, 1]), [
    "a",
    "z",
  ]);
  assert.throws(() => label.transform(["b"]));
  close(new sk.PolynomialFeatures().fitTransform([[2, 3]]), [
    [1, 2, 3, 4, 6, 9],
  ]);
  close(
    new sk.PolynomialFeatures({
      includeBias: false,
      interactionOnly: true,
    }).fitTransform([[2, 3]]),
    [[2, 3, 6]],
  );
});
test("classification metrics use sorted labels, zero division and ties", () => {
  const a = [0, 0, 1, 1, 1],
    b = [0, 1, 1, 0, 1];
  assert.deepEqual(sk.confusionMatrix(a, b, [1, 0]), [
    [2, 1],
    [1, 1],
  ]);
  close(sk.accuracyScore(a, b), 0.6);
  close(sk.precisionScore(a, b), 2 / 3);
  close(sk.recallScore(a, b), 2 / 3);
  close(sk.f1Score(a, b), 2 / 3);
  close(sk.f1Score(a, b, { average: "macro" }), 7 / 12);
  close(sk.balancedAccuracyScore(a, b), 7 / 12);
  close(sk.f1Score(a, b, { average: "micro" }), 0.6);
  close(sk.rocAucScore(a, [1, 1, 1, 1, 1]), 0.5);
  close(
    sk.logLoss(
      ["a", "b"],
      [
        [0.7, 0.3],
        [0.4, 0.6],
      ],
    ),
    -Math.log(0.42) / 2,
  );
  close(sk.precisionScore([true, false], [false, false]), 0);
  assert.throws(() => sk.rocAucScore([1, 1], [1, 2]));
  assert.throws(() =>
    sk.logLoss(
      [0, 1],
      [
        [0.2, 0.4],
        [0.4, 0.6],
      ],
    ),
  );
  assert.throws(() => sk.f1Score(["a", "b"], ["a", "a"]));
  assert.throws(() => sk.accuracyScore(["a"], [1]));
});
test("classification averages handle labels seen only in predictions", () => {
  const truth = ["a", "a", "b", "b"];
  const guesses = ["a", "b", "c", "c"];
  close(sk.balancedAccuracyScore(truth, guesses), 1 / 4);
  close(sk.f1Score(truth, guesses, { average: "macro" }), 2 / 9);
  close(sk.recallScore(truth, guesses, { average: "weighted" }), 1 / 4);
  close(sk.precisionScore(truth, guesses, { average: "macro" }), 1 / 3);
});
test("regression metrics cover constant targets and mismatched lengths", () => {
  close(sk.rootMeanSquaredError([1, 3], [1, 1]), Math.sqrt(2));
  close(sk.meanAbsoluteError([1, 3], [1, 1]), 1);
  assert.equal(sk.r2Score([1, 1], [1, 1]), 1);
  assert.equal(sk.r2Score([1, 1], [1, 0]), 0);
  assert.ok(Number.isNaN(sk.r2Score([1], [1])));
  assert.throws(() => sk.meanSquaredError([1], [1, 2]));
});

test("repeated decimal features and targets are exactly constant", () => {
  const x = [[0.1], [0.1], [0.1]];
  assert.deepEqual(new sk.StandardScaler().fitTransform(x), [[0], [0], [0]]);
  assert.equal(new sk.LinearRegression().fit(x, [3, 4, 5]).rank_, 0);
  assert.equal(sk.r2Score([0.1, 0.1, 0.1], [1, 1, 1]), 0);
  assert.deepEqual(new sk.StandardScaler().fitTransform([[1e308], [1e308]]), [
    [0],
    [0],
  ]);
  assert.equal(
    new sk.SimpleImputer().fit([[1e308], [-1e308]]).statistics_[0],
    0,
  );
});
test("cloned transformers have independent fitted statistics", () => {
  const x = [
    [1, 2],
    [3, 4],
    [5, 9],
  ];
  for (const t of [
    new sk.RobustScaler(),
    new sk.MinMaxScaler(),
    new sk.Normalizer(),
    new sk.PCA(),
    new sk.PolynomialFeatures(),
  ]) {
    const original = t.fitTransform(x);
    const clone = t.clone();
    assert.throws(() => clone.transform(x), sk.NotFittedError);
    clone.fit([
      [0, 0],
      [0, 1],
    ]);
    close(t.transform(x), original);
  }
  assert.deepEqual(
    new sk.LabelEncoder().fitTransform(["z", "a", "z"]),
    [1, 0, 1],
  );
});
test("clusterers and neighbor indexes clone configuration independently", () => {
  const x = [[0], [1], [6], [7]];
  for (const t of [
    new sk.KMeans({ nClusters: 2, init: "random", randomState: 4 }),
    new sk.DBSCAN({ eps: 2, minSamples: 2 }),
  ]) {
    const labels = t.fitPredict(x);
    assert.deepEqual(t.clone().fitPredict(x), labels);
    labels[0] = 99;
    assert.notEqual(t.labels_[0], 99);
  }
  const index = new sk.NearestNeighbors({ nNeighbors: 2 }).fit(x);
  assert.throws(() => index.clone().kneighbors([[1]]), sk.NotFittedError);
  for (const t of [
    new sk.KNeighborsClassifier(),
    new sk.KNeighborsRegressor(),
  ]) {
    assert.deepEqual(
      t.fit(x, [0, 0, 1, 1]).kneighbors([[1]], 2),
      index.kneighbors([[1]]),
    );
  }
  assert.throws(() =>
    new sk.NearestNeighbors({ metric: "unsupported" }).fit(x),
  );
});
test("custom grid search scores select and persist a winner", () => {
  const x = [[1], [2], [3], [4]],
    y = [1, 2, 3, 4];
  const search = new sk.GridSearchCV(
    ({ alpha }) => new sk.Ridge({ alpha }),
    { alpha: [1, 0] },
    { cv: 2, scoring: (a, b) => -sk.meanAbsoluteError(a, b) },
  );
  assert.throws(() => search.predict(x));
  search.fit(x, y);
  close(search.predict(x), y);
  close(sk.loadPredictor(sk.saveModel(search.bestEstimator_)).predict(x), y);
});

test("centering and scale controls leave requested columns untouched", () => {
  const x = [
    [1, 2],
    [3, 5],
    [4, 6],
  ];
  close(
    new sk.StandardScaler({ withMean: false, withStd: false }).fitTransform(x),
    x,
  );
  close(
    new sk.RobustScaler({
      withCentering: false,
      withScaling: false,
    }).fitTransform(x),
    x,
  );
  const scaler = new sk.MinMaxScaler();
  close(scaler.inverseTransform(scaler.fitTransform(x)), x);
  close(new sk.SimpleImputer({ strategy: "constant" }).fitTransform([[null]]), [
    [0],
  ]);
  assert.deepEqual(
    new sk.OneHotEncoder().fit([["a"], ["b"]]).getFeatureNamesOut(),
    ["x0_a", "x0_b"],
  );
  close(
    new sk.PCA().fit([
      [1, 1],
      [1, 1],
    ]).explainedVarianceRatio_,
    [0, 0],
  );
});
test("degenerate classes and clusters have defined scores", () => {
  assert.equal(sk.precisionScore([0, 0], [0, 0]), 0);
  assert.equal(sk.balancedAccuracyScore([1, 1], [0, 1]), 0.5);
  close(
    new sk.GaussianNB().fit([[1], [1], [1]], [1, 0, 1]).predictProba([[1]]),
    [[1 / 3, 2 / 3]],
  );
  close(sk.silhouetteScore([[1], [1], [1]], [0, 0, 1]), 0);
  const k = new sk.KMeans({ nClusters: 3, init: [[0], [5], [5]] }).fit([
    [0],
    [0.1],
    [9],
  ]);
  close(k.inertia_, 0);
});
test("no-intercept fits, constant split candidates and default forest size", () => {
  const x = [[1], [2], [3], [4]];
  const lasso = new sk.Lasso({ alpha: 0.1, fitIntercept: false }).fit(
    x,
    [1, 2, 3, 4],
  );
  assert.equal(lasso.intercept_, 0);
  const model = new sk.LogisticRegression({ fitIntercept: false }).fit(
    x,
    [0, 0, 1, 1],
  );
  close(model.predictProba([[0]]), [[0.5, 0.5]]);
  const forest = new sk.RandomForestClassifier({
    maxFeatures: "log2",
    randomState: 1,
    bootstrap: false,
  }).fit([[0], [0], [0]], [0, 1, 1]);
  assert.equal(forest.trees_.length, 100);
  close(forest.predictProba([[0]]), [[1 / 3, 2 / 3]]);
});

test("logistic optimization stops at floating-point resolution and reports unmet tolerance", () => {
  const x = [[1], [2], [3], [6]];
  const fit = new sk.LogisticRegression({ tol: 1e-22, maxIter: 200 }).fit(
    x,
    [0, 0, 1, 1],
  );
  assert.equal(fit.converged_, false);
  assert.ok(fit.nIter_ < 200);
  close(
    fit.predictProba(x),
    new sk.LogisticRegression().fit(x, [0, 0, 1, 1]).predictProba(x),
    1e-6,
  );
});

test("min-max scaling treats sub-threshold feature spans as constant", () => {
  const e = Number.EPSILON;
  const x = [
    [1, 0, 0],
    [1 + e, 9 * e, 10 * e],
  ];
  const scaler = new sk.MinMaxScaler().fit(x);
  assert.deepEqual(scaler.scale_, [1, 1, 1 / (10 * e)]);
  const scaled = scaler.transform(x);
  assert.deepEqual(scaled, [
    [0, 0, 0],
    [e, 9 * e, 1],
  ]);
  assert.deepEqual(scaler.inverseTransform(scaled), x);
  assert.deepEqual(scaler.dataMin_, x[0]);
  assert.deepEqual(scaler.dataMax_, x[1]);
  const custom = new sk.MinMaxScaler({ featureRange: [-1, 1], clip: true }).fit(
    x,
  );
  assert.deepEqual(custom.scale_, [2, 2, 2 / (10 * e)]);
  assert.deepEqual(custom.transform([[5, -5, 100]]), [[1, -1, 1]]);
});

test("median imputation keeps finite targets near the limits of float64", () => {
  const m = Number.MAX_VALUE;
  const imputer = new sk.SimpleImputer({ strategy: "median" });
  imputer.fit([
    [m, -m, -m, m],
    [m, -m, m, null],
    [null, null, null, m],
    [null, null, null, m],
  ]);
  assert.deepEqual(imputer.statistics_, [m, -m, 0, m]);
  assert.deepEqual(imputer.transform([[null, NaN, null, null]]), [
    [m, -m, 0, m],
  ]);
});
