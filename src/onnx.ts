import {
  check,
  fitted,
  type Label,
  type Predictor,
  type Table,
} from "./core.js";
import { PCA } from "./decomposition.js";
import {
  ElasticNet,
  Lasso,
  LinearRegression,
  LogisticRegression,
  Ridge,
} from "./linear.js";
import { NamedPredictor } from "./named.js";
import { loadModel, saveModel } from "./persistence.js";
import { Pipeline, TransformerPipeline, type Step } from "./pipeline.js";
import {
  MinMaxScaler,
  RobustScaler,
  SimpleImputer,
  StandardScaler,
} from "./preprocessing.js";

// ONNX TensorProto.DataType. Preserve fitted coefficients and transforms in binary64.
const DOUBLE = 11,
  STRING = 8,
  BOOL = 9;

function tensorInfo(name: string, elemType: number, width?: number) {
  const dim = [
    { dimParam: "batch" },
    ...(width === undefined ? [] : [{ dimValue: String(width) }]),
  ];
  return { name, type: { tensorType: { elemType, shape: { dim } } } };
}

function text(value: string) {
  check(!/[\ud800-\udfff]/u.test(value), "ONNX expects Unicode strings");
  // ProtoJSON represents TensorProto.string_data as base64 of UTF-8 bytes.
  let binary = "";
  for (const byte of new TextEncoder().encode(value)) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

type Constant = {
  name: string;
  dims: string[];
  dataType: number;
  doubleData?: number[];
  int32Data?: number[];
  stringData?: string[];
};
type Node = {
  input: string[];
  output: string[];
  opType: string;
  attribute?: { name: string; type: string; i: string }[];
};

class Graph {
  readonly node: Node[] = [];
  readonly initializer: Constant[] = [];
  readonly output: ReturnType<typeof tensorInfo>[] = [];
  readonly input: ReturnType<typeof tensorInfo>[];
  private readonly used: Set<string>;

  constructor(width: number, names?: readonly string[]) {
    this.input = names
      ? names.map((name) => tensorInfo(name, DOUBLE, 1))
      : [tensorInfo("features", DOUBLE, width)];
    this.used = new Set(this.input.map((x) => x.name));
    for (const name of this.used) {
      check(
        !/[\ud800-\udfff]/u.test(name),
        "ONNX expects Unicode feature names",
      );
    }
  }
  private name(base: string) {
    let key = base;
    for (let i = 1; this.used.has(key); i++) {
      key = base + "_" + i;
    }
    this.used.add(key);
    return key;
  }
  constant(values: number[], dims = [values.length]) {
    const name = this.name("weight_" + this.initializer.length);
    this.initializer.push({
      name,
      dims: dims.map(String),
      dataType: DOUBLE,
      doubleData: values,
    });
    return name;
  }
  labels(classes: Label[]) {
    const name = this.name("classes");
    const dims = [String(classes.length)];
    const type = typeof classes[0];
    if (type === "string") {
      this.initializer.push({
        name,
        dims,
        dataType: STRING,
        stringData: classes.map((x) => text(String(x))),
      });
      return { name, type: STRING };
    }
    if (type === "boolean") {
      this.initializer.push({
        name,
        dims,
        dataType: BOOL,
        int32Data: classes.map(Number),
      });
      return { name, type: BOOL };
    }
    this.initializer.push({
      name,
      dims,
      dataType: DOUBLE,
      doubleData: classes.map(Number),
    });
    return { name, type: DOUBLE };
  }
  op(
    opType: string,
    input: string[],
    attributes?: Record<string, number>,
    base?: string,
  ) {
    const name = this.name(base ?? "value_" + this.node.length);
    const node: Node = { input, output: [name], opType };
    if (attributes) {
      node.attribute = Object.entries(attributes).map(([name, i]) => ({
        name,
        i: String(i),
        type: "INT",
      }));
    }
    this.node.push(node);
    return name;
  }
  // Coefficients are stored as [outputs, features]. MatMul expects [features, outputs].
  project(input: string, rows: number[][]) {
    const width = rows[0].length;
    const values = new Array<number>(width * rows.length);
    for (let j = 0; j < width; j++) {
      for (let i = 0; i < rows.length; i++) {
        values[j * rows.length + i] = rows[i][j];
      }
    }
    return this.op("MatMul", [
      input,
      this.constant(values, [width, rows.length]),
    ]);
  }
  transform(input: string, step: Step): string {
    const binary = (op: string, values: number[]) =>
      this.op(op, [input, this.constant(values)]);
    if (step instanceof TransformerPipeline) {
      for (const child of fitted(step.steps_)) {
        input = this.transform(input, child);
      }
    } else if (step instanceof SimpleImputer) {
      input = this.op("Where", [
        this.op("IsNaN", [input]),
        this.constant(fitted(step.statistics_)),
        input,
      ]);
    } else if (step instanceof StandardScaler) {
      if (step.options.withMean !== false) {
        input = binary("Sub", fitted(step.mean_));
      }
      if (step.options.withStd !== false) {
        input = binary("Div", fitted(step.scale_));
      }
    } else if (step instanceof RobustScaler) {
      input = binary("Sub", fitted(step.center_));
      input = binary("Div", fitted(step.scale_));
    } else if (step instanceof MinMaxScaler) {
      const [low, high] = step.options.featureRange ?? [0, 1];
      const min = fitted(step.dataMin_);
      check(
        Number.isFinite(high - low) &&
          fitted(step.dataMax_).every((v, j) => Number.isFinite(v - min[j])),
        "ONNX MinMaxScaler requires finite feature spans",
      );
      input = binary("Sub", min);
      input = binary("Mul", fitted(step.scale_));
      input = binary("Add", [low]);
      if (step.options.clip) {
        input = this.op("Clip", [
          input,
          this.constant([low], []),
          this.constant([high], []),
        ]);
      }
    } else if (step instanceof PCA) {
      input = binary("Sub", fitted(step.mean_));
      input = this.project(input, fitted(step.components_));
      if (step.options.whiten) {
        input = binary(
          "Div",
          fitted(step.explainedVariance_).map((v) =>
            Math.max(Number.EPSILON, Math.sqrt(v)),
          ),
        );
      }
    } else {
      throw new RangeError(
        "Unsupported ONNX transformation: " + step.constructor.name,
      );
    }
    return input;
  }
  classify(input: string, classifier: LogisticRegression) {
    const classes = fitted(classifier.classes_);
    let coefficients = fitted(classifier.coef_);
    let bias = fitted(classifier.intercept_);
    // A binary model stores only the second class's logit. The first logit is zero.
    if (classes.length === 2) {
      coefficients = [
        new Array<number>(coefficients[0].length).fill(0),
        ...coefficients,
      ];
      bias = [0, ...bias];
    }
    const logits = this.op("Add", [
      this.project(input, coefficients),
      this.constant(bias),
    ]);
    const probabilities = this.op(
      "Softmax",
      [logits],
      { axis: 1 },
      "probabilities",
    );
    const indices = this.op("ArgMax", [probabilities], {
      axis: 1,
      keepdims: 0,
    });
    const labels = this.labels(classes);
    const label = this.op(
      "Gather",
      [labels.name, indices],
      { axis: 0 },
      "label",
    );
    this.output.push(
      tensorInfo(label, labels.type),
      tensorInfo(probabilities, DOUBLE, classes.length),
    );
  }
}

/** Export a fitted numeric predictor as ONNX ProtoJSON, ready for modelFromJson from onnx-typescript. */
export function toOnnxJson(input: NamedPredictor | Predictor<Label, Table>) {
  // Use the persistence checks and isolate all exported arrays from subsequent refits.
  const saved = loadModel(saveModel(input));
  const names =
    saved instanceof NamedPredictor ? saved.featureNamesIn_ : undefined;
  const model = saved instanceof NamedPredictor ? saved.estimator : saved;
  check("nFeaturesIn_" in saved, "Expected a fitted predictor");
  const width = fitted(saved.nFeaturesIn_);
  const builder = new Graph(width, names);
  let features = builder.input[0].name;
  if (builder.input.length > 1) {
    features = builder.op(
      "Concat",
      builder.input.map((x) => x.name),
      { axis: 1 },
    );
  }
  if (model instanceof Pipeline) {
    for (const step of fitted(model.steps_)) {
      features = builder.transform(features, step);
    }
  }
  const estimator =
    model instanceof Pipeline ? fitted(model.estimator_) : model;
  if (estimator instanceof LogisticRegression) {
    builder.classify(features, estimator);
  } else if (
    estimator instanceof LinearRegression ||
    estimator instanceof Ridge ||
    estimator instanceof ElasticNet ||
    estimator instanceof Lasso
  ) {
    const score = builder.op("MatMul", [
      features,
      builder.constant(fitted(estimator.coef_)),
    ]);
    const prediction = builder.op(
      "Add",
      [score, builder.constant([fitted(estimator.intercept_)], [])],
      undefined,
      "prediction",
    );
    builder.output.push(tensorInfo(prediction, DOUBLE));
  } else {
    throw new RangeError(
      "Unsupported ONNX estimator: " + estimator.constructor.name,
    );
  }
  const { node, input: inputs, output, initializer } = builder;
  return {
    irVersion: "9",
    opsetImport: [{ domain: "", version: "18" }],
    producerName: "sklearn-typescript",
    graph: { name: "predict", node, input: inputs, output, initializer },
    ...(estimator instanceof LogisticRegression && {
      metadataProps: [
        { key: "classes", value: JSON.stringify(estimator.classes_) },
      ],
    }),
  };
}
