import assert from "node:assert/strict";
import test from "node:test";
import {
  ElasticNet,
  Lasso,
  LinearRegression,
  LogisticRegression,
  MinMaxScaler,
  NamedPredictor,
  NotFittedError,
  PCA,
  Pipeline,
  PolynomialFeatures,
  Ridge,
  RobustScaler,
  SimpleImputer,
  StandardScaler,
  TransformerPipeline,
  DecisionTreeRegressor,
  saveModel,
  loadNamedPredictor,
  loadPredictor,
  toOnnxJson,
} from "sklearn-typescript";

const x = [
  [-1, 0],
  [0, 2],
  [1, 3],
  [4, -2],
  [5, 1],
  [7, 1],
];
const y = [-2, 4, 0, 8, 5, -1];
const rows = x.map(([a, b]) => ({ b, a }));
const operators = (graph) => graph.node.map((n) => n.opType);

test("export positional linear estimators with binary64 coefficients detached from the fitted predictor", () => {
  for (const predictor of [
    new LinearRegression(),
    new Ridge(),
    new Lasso(),
    new ElasticNet(),
  ]) {
    predictor.fit(x, y);
    const model = toOnnxJson(predictor);
    const { graph } = model;
    assert.equal(model.irVersion, "9");
    assert.deepEqual(model.opsetImport, [{ domain: "", version: "18" }]);
    assert.deepEqual(
      graph.input.map((i) => i.name),
      ["features"],
    );
    assert.deepEqual(graph.input[0].type.tensorType.shape.dim, [
      { dimParam: "batch" },
      { dimValue: "2" },
    ]);
    assert.deepEqual(operators(graph), ["MatMul", "Add"]);
    assert.deepEqual(graph.initializer[0].doubleData, predictor.coef_);
    assert.deepEqual(graph.initializer[1].dims, []);
    assert.deepEqual(graph.initializer[1].doubleData, [predictor.intercept_]);
    assert.equal(graph.output[0].type.tensorType.elemType, 11);
    assert.deepEqual(graph.output[0].type.tensorType.shape.dim, [
      { dimParam: "batch" },
    ]);
    assert.deepEqual(toOnnxJson(loadPredictor(saveModel(predictor))), model);
    const saved = JSON.stringify(model);
    predictor.coef_[1] = 1234;
    assert.equal(JSON.stringify(model), saved);
  }
});

test("named pipelines retain learned step order, missing values and reduced feature width", () => {
  const model = new NamedPredictor(
    new Pipeline(
      [
        new SimpleImputer(),
        new TransformerPipeline([
          new StandardScaler({ withStd: false }),
          new RobustScaler(),
        ]),
        new MinMaxScaler({ clip: true, featureRange: [-2, 3] }),
        new PCA({ nComponents: 1, whiten: true }),
      ],
      new Ridge(),
    ),
    ["a", "b"],
  ).fit([...rows, { a: null, b: 3 }], [...y, 4]);
  const json = toOnnxJson(model);
  assert.deepEqual(json, toOnnxJson(loadNamedPredictor(saveModel(model))));
  assert.deepEqual(
    json.graph.input.map((i) => i.name),
    ["a", "b"],
  );
  assert.deepEqual(operators(json.graph), [
    "Concat",
    "IsNaN",
    "Where",
    "Sub",
    "Sub",
    "Div",
    "Sub",
    "Mul",
    "Add",
    "Clip",
    "Sub",
    "MatMul",
    "Div",
    "MatMul",
    "Add",
  ]);
  assert.deepEqual(json.graph.initializer.at(-2).dims, ["1"]);
});

test("logistic graphs use full class order for binary, boolean and multilingual labels", () => {
  for (const labels of [
    ["東京", "A", "東京", "東京", "A", "A"],
    [true, true, false, false, true, false],
    [5.5, 1, 2, 1, 2, 5.5],
  ]) {
    const predictor = new LogisticRegression().fit(x, labels);
    const saved = saveModel(predictor);
    const { graph, metadataProps } = toOnnxJson(predictor);
    assert.equal(saveModel(predictor), saved);
    const classes = predictor.classes_;
    assert.deepEqual(JSON.parse(metadataProps[0].value), classes);
    assert.deepEqual(operators(graph), [
      "MatMul",
      "Add",
      "Softmax",
      "ArgMax",
      "Gather",
    ]);
    assert.deepEqual(
      graph.output.map((x) => x.name),
      ["label", "probabilities"],
    );
    const [coefficients, bias, lookup] = graph.initializer;
    if (classes.length === 2) {
      assert.deepEqual(bias.doubleData, [0, ...predictor.intercept_]);
      assert.deepEqual(
        coefficients.doubleData,
        predictor.coef_[0].flatMap((v) => [0, v]),
      );
    } else {
      assert.deepEqual(
        coefficients.doubleData,
        [0, 1].flatMap((i) => predictor.coef_.map((row) => row[i])),
      );
    }
    if (typeof classes[0] === "string") {
      assert.deepEqual(
        lookup.stringData.map((x) => Buffer.from(x, "base64").toString()),
        classes,
      );
    } else if (typeof classes[0] === "boolean") {
      assert.deepEqual(lookup.int32Data, classes.map(Number));
    } else {
      assert.deepEqual(lookup.doubleData, classes);
    }
  }
});

test("generated values avoid collisions with arbitrary input feature names", () => {
  const model = new NamedPredictor(
    new LogisticRegression().fit(x, [1, 1, 1, 2, 2, 2]),
    ["label", "weight_0"],
  );
  const { graph } = toOnnxJson(model);
  const names = [
    ...graph.input.map((x) => x.name),
    ...graph.initializer.map((x) => x.name),
    ...graph.node.flatMap((x) => x.output),
  ];
  assert.equal(new Set(names).size, names.length);
  assert.equal(graph.output[0].name, "label_1");
  const single = new NamedPredictor(new LinearRegression(), ["prediction"]).fit(
    rows.map(({ a }) => ({ prediction: a })),
    y,
  );
  assert.deepEqual(operators(toOnnxJson(single).graph), ["MatMul", "Add"]);
});

test("unsupported estimators, invalid state and unpaired surrogates fail at export", () => {
  assert.throws(() => toOnnxJson(new Ridge()), NotFittedError);
  assert.throws(
    () => toOnnxJson(new DecisionTreeRegressor().fit(x, y)),
    /Unsupported ONNX estimator/,
  );
  const squared = new Pipeline(
    [new PolynomialFeatures()],
    new LinearRegression(),
  ).fit(x, y);
  assert.throws(() => toOnnxJson(squared), /Unsupported ONNX transformation/);
  const fitted = new LogisticRegression().fit(x, [
    "a",
    "b",
    "a",
    "b",
    "a",
    "b",
  ]);
  fitted.classes_[0] = "\ud800";
  assert.throws(() => toOnnxJson(fitted), /Unicode/);
  const malformed = new NamedPredictor(new Ridge().fit(x, y), ["a", "\ud800"]);
  assert.throws(() => toOnnxJson(malformed), /Unicode/);
  malformed.estimator.coef_.pop();
  assert.throws(() => toOnnxJson(malformed), /length|match|Expected|size/);
});
