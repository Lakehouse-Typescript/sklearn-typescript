import * as sk from "../dist/index.js";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export function compare(data) {
  let checks = 0,
    values = 0;
  const worst = {},
    errors = [];
  for (const c of data.cases) {
    const { seed, x, y, query, labels } = c;
    function check(key, actual, expected = c[key], tol = 1e-9) {
      checks++;
      function walk(a, b) {
        if (Array.isArray(b)) {
          if (!Array.isArray(a) || a.length !== b.length)
            throw Error("shape mismatch");
          b.forEach((v, i) => walk(a[i], v));
          return;
        }
        values++;
        const diff = Math.abs(a - b);
        worst[key] = Math.max(worst[key] ?? 0, diff);
        if (!Number.isFinite(diff) || diff > tol * (1 + Math.abs(b)))
          throw Error(a + " vs " + b);
      }
      try {
        walk(actual, expected);
      } catch (e) {
        errors.push("seed " + seed + " " + key + " " + e.message);
      }
    }
    const foldOpts = { randomState: seed, shuffle: true, nSplits: 4 };
    for (const stratify of [true, false]) {
      const s = sk.trainTestSplit(x, labels, {
        testSize: 0.3,
        randomState: seed,
        stratify,
      });
      check(stratify ? "stratified" : "split", [s.trainIndices, s.testIndices]);
    }
    check(
      "folds",
      new sk.KFold(foldOpts).split(x).map((f) => f.test),
    );
    check(
      "classFolds",
      new sk.StratifiedKFold(foldOpts).split(x, labels).map((f) => f.test),
    );
    check(
      "cv",
      sk.crossValScore(
        new sk.Pipeline([new sk.StandardScaler()], new sk.Ridge()),
        x,
        y,
        { cv: 4 },
      ),
    );
    for (const name of ["LinearRegression", "Ridge"]) {
      for (const [kind, a] of Object.entries({
        tall: x,
        wide: x.slice(0, 3),
        singular: x.map((row) => [...row, row[0] + row[1]]),
      })) {
        check(
          name + kind,
          new sk[name]().fit(a, y.slice(0, a.length)).coef_,
          c.estimates[name + kind],
        );
      }
    }
    const prob = new sk.LogisticRegression({
      alpha: 1 / 0.6,
      tol: 1e-10,
      maxIter: 500,
    })
      .fit(x, labels)
      .predictProba(query);
    check("logistic", prob, c.logistic, 1e-6);
    check("nb", new sk.GaussianNB().fit(x, labels).predictProba(query));
    check(
      "neighbors",
      new sk.KNeighborsClassifier({ weights: "distance" })
        .fit(x, labels)
        .predictProba(query),
    );
    check("neighborReg", new sk.KNeighborsRegressor().fit(x, y).predict(query));
    check(
      "tree",
      new sk.DecisionTreeRegressor({ maxDepth: 3, randomState: seed })
        .fit(x, y)
        .predict(query),
    );
    check(
      "treeClass",
      new sk.DecisionTreeClassifier({ maxDepth: 5, randomState: seed })
        .fit(x, labels)
        .predictProba(query),
    );
    const forest = { nEstimators: 7, maxDepth: 4, randomState: seed };
    check(
      "forest",
      new sk.RandomForestRegressor(forest).fit(x, y).predict(query),
    );
    check(
      "forestClass",
      new sk.RandomForestClassifier(forest).fit(x, labels).predictProba(query),
    );
    check("robust", new sk.RobustScaler().fit(x).transform(query));
    check("normalizer", new sk.Normalizer().fit(x).transform(query));
    check(
      "lasso",
      new sk.Lasso({ alpha: 0.05, tol: 1e-12 }).fit(x, y).predict(query),
    );
    check(
      "elastic",
      new sk.ElasticNet({ alpha: 0.04, l1Ratio: 0.3, tol: 1e-12 })
        .fit(x, y)
        .predict(query),
    );
    check("standard", new sk.StandardScaler().fit(x).transform(query));
    check("minmax", new sk.MinMaxScaler().fit(x).transform(query));
    const pca = new sk.PCA({ nComponents: 3 }).fit(x);
    check("pca", pca.transform(query));
    check("explained", pca.explainedVarianceRatio_);
    const km = new sk.KMeans({ nClusters: 3, randomState: seed }).fit(x);
    check("centers", km.clusterCenters_);
    check("clusters", km.labels_);
    check("inertia", km.inertia_);
    check("dbscan", new sk.DBSCAN({ eps: 1.35, minSamples: 3 }).fitPredict(x));
    check("silhouette", sk.silhouetteScore(x, c.clusters));
    check("f1", sk.f1Score(labels, c.clusters, { average: "weighted" }));
    check(
      "loss",
      sk.logLoss(labels.slice(0, 8), c.logistic, [...new Set(labels)].sort()),
    );
    check(
      "auc",
      sk.rocAucScore(
        labels.map((v) => v === 0),
        x.map((r) => Math.round(r[0] * 10) / 10),
      ),
    );
  }
  if (errors.length)
    throw Error(
      errors.length + " mismatches\n" + errors.slice(0, 20).join("\n"),
    );
  return {
    version: data.version,
    seeds: data.cases.length,
    checks,
    values,
    worst,
  };
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  console.log(compare(JSON.parse(readFileSync(0, "utf8"))));
