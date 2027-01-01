import assert from "node:assert/strict";
import test from "node:test";
import {
  Table,
  decimal,
  field,
  recordBatchFromArrays,
  schema,
  tableFromArrays,
  tableFromIPC,
  tableToIPC,
  timestamp,
  vectorFromArray,
} from "arrow-typescript";
import {
  ColumnTransformer,
  KNeighborsClassifier,
  KMeans,
  LinearRegression,
  LogisticRegression,
  NamedPredictor,
  NamedTransformer,
  NotFittedError,
  OneHotEncoder,
  PCA,
  Pipeline,
  PolynomialFeatures,
  SimpleImputer,
  StandardScaler,
  TransformerPipeline,
  loadModel,
  loadNamedPredictor,
  loadNamedTransformer,
  loadPredictor,
  loadTransformer,
  saveModel,
} from "../dist/index.js";

const matrix = [
  [1, 2],
  [2, 1],
  [3, 4],
  [4, 3],
];
const target = [5, 4, 11, 10];
const rows = matrix.map(([a, b], i) => ({ b, id: BigInt(i), a, y: target[i] }));
const regression = () => new NamedPredictor(new LinearRegression(), ["a", "b"]);

test("a standalone named preprocessor learns from a single projection and reloads for prediction", () => {
  const names = ["a", "b"];
  const scaler = new NamedTransformer(new StandardScaler(), names);
  names.reverse();
  const batch = recordBatchFromArrays({
    b: [20, 10, 30, 40],
    target: [101, 201, 301, 401],
    a: [0n, 1n, 3n, 7n],
  }).slice(1, 3);
  const reads = [];
  const input = {
    numRows: batch.numRows,
    schema: batch.schema,
    getChildAt(i) {
      reads.push(i);
      assert.notEqual(i, 1);
      return batch.getChildAt(i);
    },
  };
  assert.deepEqual(scaler.fitTransform(input), [
    [-1, -1],
    [1, 1],
  ]);
  assert.deepEqual(reads, [2, 0]);
  const json = saveModel(scaler);
  const restored = loadNamedTransformer(json);
  assert.ok(loadModel(json) instanceof NamedTransformer);
  assert.equal(saveModel(restored), json);
  assert.deepEqual(restored.featureNamesIn_, ["a", "b"]);
  assert.throws(() => restored.featureNamesIn_.reverse(), TypeError);
  assert.deepEqual(restored.transform([{ b: 40, a: 0, target: 500 }]), [
    [-2, 2],
  ]);
  assert.deepEqual(restored.transform(batch.slice(0, 0)), []);
  assert.deepEqual(restored.transform([]), []);
  assert.throws(() => restored.clone().transform(batch), NotFittedError);
  assert.throws(() => restored.transform([{ b: 2 }]), /Missing column "a"/);
  assert.throws(() => loadNamedPredictor(json), /named predictor/);
  assert.throws(() => loadTransformer(json), /positional transformer/);
  const positional = loadTransformer(saveModel(restored.transformer));
  assert.deepEqual(positional.transform([[0, 40]]), [[-2, 2]]);
  assert.throws(() => new NamedTransformer(positional, ["only"]), /width/);
  assert.throws(
    () => new NamedTransformer(positional, ["x", "x"]),
    /Duplicate/,
  );
  const invalid = JSON.parse(json);
  invalid.model.transformer_ = JSON.parse(
    saveModel(regression().fit(rows, "y")),
  ).model.estimator_;
  assert.throws(
    () => loadNamedTransformer(JSON.stringify(invalid)),
    /Expected a transformer/,
  );
});

test("named preprocessing handles multiple output columns and unseen categories after reload", () => {
  const data = [
    { city: "東京", fare: 0 },
    { city: "Lima", fare: 2 },
  ];
  const columns = new ColumnTransformer([
    { columns: [0], transformer: new StandardScaler() },
    {
      columns: [1],
      transformer: new OneHotEncoder({ handleUnknown: "ignore" }),
    },
  ]);
  const fitted = new NamedTransformer(new TransformerPipeline([columns]), [
    "fare",
    "city",
  ]).fit(data);
  const restored = loadNamedTransformer(saveModel(fitted));
  assert.deepEqual(restored.getFeatureNamesOut(), [
    "fare",
    "city_Lima",
    "city_東京",
  ]);
  assert.deepEqual(
    restored.transform(
      tableFromArrays({ city: ["東京", "Paris"], fare: [2, 1] }),
    ),
    [
      [1, 0, 1],
      [0, 0, 0],
    ],
  );
});

test("output names follow transformed column order, dropped levels and passthrough columns", () => {
  const pipeline = new NamedTransformer(
    new ColumnTransformer(
      [
        {
          columns: [1],
          transformer: new OneHotEncoder({
            drop: "if_binary",
            handleUnknown: "ignore",
          }),
        },
        { columns: [2, 0], transformer: new PolynomialFeatures({ degree: 2 }) },
      ],
      { remainder: "passthrough" },
    ),
    ["cost", "tier", "count", "age"],
  );
  assert.throws(() => pipeline.getFeatureNamesOut(), NotFittedError);
  pipeline.fit([
    { cost: 3, count: 4, tier: "A", age: 10 },
    { cost: 2, count: 5, tier: "B", age: 20 },
  ]);
  const restored = loadNamedTransformer(saveModel(pipeline));
  const expected = [
    "tier_B",
    "1",
    "count",
    "cost",
    "count^2",
    "count cost",
    "cost^2",
    "age",
  ];
  assert.deepEqual(restored.getFeatureNamesOut(), expected);
  assert.deepEqual(
    restored.transform([
      { cost: 3, count: 4, tier: "A", age: 10 },
      { cost: 3, count: 4, tier: "B", age: 10 },
      { cost: 3, count: 4, tier: "C", age: 10 },
    ]),
    [
      [0, 1, 4, 3, 16, 12, 9, 10],
      [1, 1, 4, 3, 16, 12, 9, 10],
      [0, 1, 4, 3, 16, 12, 9, 10],
    ],
  );
  const x = [
    [0, 1],
    [1, 2],
    [3, 4],
  ];
  assert.deepEqual(new PCA({ nComponents: 1 }).fit(x).getFeatureNamesOut(), [
    "pca0",
  ]);
  assert.deepEqual(
    new KMeans({ nClusters: 2, randomState: 0 }).fit(x).getFeatureNamesOut(),
    ["kmeans0", "kmeans1"],
  );
  assert.throws(
    () => new StandardScaler().fit(x).getFeatureNamesOut(["only"]),
    /one name/,
  );
});

test("saved feature order survives reversed records, extra fields and Arrow batches", () => {
  const names = ["a", "b"];
  const model = new NamedPredictor(new LinearRegression(), names).fit(
    rows,
    "y",
  );
  names.reverse();
  const json = saveModel(model);
  const restored = loadNamedPredictor(json);
  assert.ok(loadModel(json) instanceof NamedPredictor);
  assert.equal(saveModel(restored), json);
  assert.deepEqual(restored.featureNamesIn_, ["a", "b"]);
  assert.throws(() => restored.featureNamesIn_.reverse(), TypeError);
  assert.equal(restored.task, "regression");
  assert.equal(restored.nFeaturesIn_, 2);
  assert.deepEqual(
    restored.predict([
      { b: 2, a: 1, id: 2n ** 62n },
      { a: 2, b: 1 },
    ]),
    [5, 4],
  );
  assert.equal(restored.score(rows, "y"), 1);
  assert.equal(restored.score(rows, target), 1);
  const batch = recordBatchFromArrays({
    b: [2, 1, 4, 3],
    id: [1, 2, 3, 4],
    a: [1n, 2n, 3n, 4n],
  });
  assert.deepEqual(restored.predict(batch), target);
  assert.deepEqual(restored.predict(batch.slice(1, 3)), target.slice(1, 3));
  assert.deepEqual(restored.predict(batch.slice(1, 1)), []);
  assert.deepEqual(restored.predict([]), []);
  assert.throws(() => restored.predictProba(rows), /predictProba/);
  assert.throws(() => restored.clone().predict(rows), NotFittedError);
  assert.deepEqual(restored.clone().fit(batch, target).predict(rows), target);
});

test("Arrow IPC slices, empty batches, categorical values and numeric missing values match a positional pipeline", () => {
  const batch = recordBatchFromArrays({
    ignored: vectorFromArray([1n, 2n, 3n, 4n, 5n, 6n, 7n, 8n], timestamp("ns")),
    tier: ["x", "A", "B", "A", "B", "A", "B", "x"],
    paid: [true, false, true, false, true, false, true, true],
    spend: [0n, null, 8n, 1n, 7n, 2n, 9n, 0n],
    label: ["x", "low", "high", "low", "high", "low", "high", "x"],
  });
  const table = new Table(batch.schema, [
    batch.slice(0, 4),
    batch.slice(4, 4),
    batch.slice(4),
  ]);
  const pipeline = new Pipeline(
    [
      new ColumnTransformer([
        { columns: [0], transformer: new SimpleImputer() },
        {
          columns: [1, 2],
          transformer: new OneHotEncoder({ handleUnknown: "ignore" }),
        },
      ]),
    ],
    new LogisticRegression(),
  );
  const baseline = pipeline.clone().fit(
    [
      [null, "A", false],
      [8, "B", true],
      [1, "A", false],
      [7, "B", true],
      [2, "A", false],
      [9, "B", true],
    ],
    ["low", "high", "low", "high", "low", "high"],
  );
  for (const format of ["file", "stream"]) {
    const sliced = tableFromIPC(
      tableToIPC(table, format, { dictionaryColumns: ["tier"] }),
    ).slice(1, 7);
    assert.equal(sliced.batches.length, 2);
    const trained = new NamedPredictor(pipeline.clone(), [
      "spend",
      "tier",
      "paid",
    ]).fit(sliced, "label");
    const model = loadNamedPredictor(saveModel(trained));
    assert.deepEqual(model.classes_, ["high", "low"]);
    assert.equal(model.score(sliced, "label"), 1);
    const values = [
      { tier: "A", paid: false, spend: null },
      { paid: true, spend: 8, tier: "new" },
    ];
    const expected = [
      [null, "A", false],
      [8, "new", true],
    ];
    assert.deepEqual(model.predict(values), baseline.predict(expected));
    assert.deepEqual(
      model.predictProba(values),
      baseline.predictProba(expected),
    );
    assert.deepEqual(model.predictProba(sliced.slice(0, 0)), []);
    assert.deepEqual(model.predict(sliced.select(["tier", "paid", "spend"])), [
      "low",
      "high",
      "low",
      "high",
      "low",
      "high",
    ]);
  }
});

test("already fitted positional predictors can be named and reloaded", () => {
  const positional = new KNeighborsClassifier({ nNeighbors: 1 }).fit(matrix, [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.throws(() => new NamedPredictor(positional, ["a"]), /width/);
  const named = new NamedPredictor(positional, ["a", "b"]);
  assert.deepEqual(loadNamedPredictor(saveModel(named)).predict(rows), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.throws(() => loadPredictor(saveModel(named)), /loadNamedPredictor/);
  assert.throws(
    () => loadNamedPredictor(saveModel(positional)),
    /named predictor/,
  );
  assert.throws(() => saveModel(named.clone()), NotFittedError);
});

test("missing fields are distinct from null and inherited properties", () => {
  const model = regression().fit(rows, target);
  assert.throws(
    () => model.predict([{ a: 1, b: 2 }, { a: 3 }]),
    /Missing column "b" at row 1/,
  );
  assert.throws(
    () => model.predict([Object.assign(Object.create({ b: 2 }), { a: 1 })]),
    /Missing column "b"/,
  );
  assert.throws(
    () => model.predict(tableFromArrays({ a: [1], B: [2] })),
    /Missing column "b"/,
  );
  assert.throws(() => model.predict([{ a: null, b: 2 }]), /finite numbers/);
  assert.throws(
    () => model.predict([{ a: undefined, b: 2 }]),
    /Invalid value in column "a"/,
  );
  assert.throws(() => model.predict([[1, 2]]), /named records/);
  assert.throws(() => model.fit(rows, "b"), /distinct/);
  assert.throws(
    () => model.fit([{ a: 1, b: 2, y: null }], "y"),
    /Missing target/,
  );
  assert.throws(() => model.fit(rows, [1]), /aligned/);
  assert.deepEqual(model.predict(rows), target);
  const tricky = new NamedPredictor(model.estimator, ["__proto__", "toString"]);
  assert.deepEqual(tricky.predict([{ ["__proto__"]: 1, toString: 2 }]), [5]);
});

test("selected integers must be safe and selected Arrow units explicit", () => {
  const model = regression().fit(rows, "y");
  const wide = 2n ** 53n + 1n;
  for (const a of [wide, -wide, Number(wide)])
    assert.throws(
      () => model.predict([{ a, b: 1 }]),
      /Unsafe integer in column "a"/,
    );
  const ints = tableFromArrays({ a: [wide], b: [1], y: [0] });
  assert.throws(() => model.predict(ints), /Unsafe integer/);
  assert.throws(
    () => model.fit(tableFromArrays({ a: [1], b: [2], y: [wide] }), "y"),
    /Unsafe integer in column "y"/,
  );
  assert.throws(
    () => model.fit(rows, [Number(wide), 0, 0, 0]),
    /Unsafe integer/,
  );
  for (const type of [decimal(12, 2), timestamp("ms")]) {
    const data = tableFromArrays(
      { a: [1234n], b: [1] },
      schema([field("a", type), field("b", "int32")]),
    );
    assert.throws(
      () => model.predict(data),
      /Unsupported Arrow type for column "a"/,
    );
  }
  assert.throws(() => model.predict([{ a: Infinity, b: 1 }]), /Invalid value/);
  assert.throws(() => model.predict([{ a: [1], b: 1 }]), /Invalid value/);
});

test("only selected vectors are read and invalid column metadata fails before prediction", () => {
  const model = regression().fit(rows, "y");
  const batch = recordBatchFromArrays({ b: [2], large: [1n], a: [1] });
  const requests = [];
  const table = {
    numRows: batch.numRows,
    schema: batch.schema,
    getChildAt(i) {
      requests.push(i);
      return batch.getChildAt(i);
    },
  };
  assert.deepEqual(model.predict(table), [5]);
  assert.deepEqual(requests, [2, 0]);
  assert.throws(
    () => model.predict({ ...table, numRows: 2 }),
    /Invalid Arrow column/,
  );
  const fields = [...batch.schema.fields, field("a", "int32")];
  assert.throws(
    () => model.predict({ ...table, schema: { fields } }),
    /Duplicate column/,
  );
});

test("constructor and model loader validate the saved mapping and the fitted width", () => {
  for (const names of [[], [""], ["a", "a"], ["a", 1]])
    assert.throws(
      () => new NamedPredictor(new LinearRegression(), names),
      /feature/,
    );
  const json = saveModel(regression().fit(rows, "y"));
  for (const patch of [
    { featureNamesIn_: ["a", "a"] },
    { featureNamesIn_: ["a", null] },
    { featureNamesIn_: ["a"] },
    { nFeaturesIn_: 1, featureNamesIn_: ["a"] },
    {
      estimator_: JSON.parse(saveModel(new SimpleImputer().fit(matrix))).model,
    },
  ]) {
    const saved = JSON.parse(json);
    Object.assign(saved.model, patch);
    assert.throws(() => loadModel(JSON.stringify(saved)), RangeError);
  }
});

test("a named scaler uses every logical row in a run-end encoded feature", () => {
  const type = { kind: "runEndEncoded", fields: [{ type: "int64", nullable: false }, { type: "float64" }] };
  const values = [1, 1, 3, 3];
  const input = {
    numRows: values.length,
    schema: { fields: [{ name: "value", type }] },
    getChildAt: () => ({ length: values.length, get: i => values[i] }),
  };
  const scaler = new NamedTransformer(new StandardScaler(), ["value"]);
  assert.deepEqual(scaler.fitTransform(input), [[-1], [-1], [1], [1]]);
  type.fields[1].type = { kind: "timestamp", unit: "ns" };
  assert.throws(() => scaler.transform(input), /Unsupported Arrow type/);
});
