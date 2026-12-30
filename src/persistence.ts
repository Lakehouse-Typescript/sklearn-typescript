import { Classifier, Regressor, Transform } from "./base.js";
import {
  check,
  fitted,
  integer,
  matrix,
  numeric,
  unique,
  type Label,
  type Predictor,
  type Table,
} from "./core.js";
import { KMeans, DBSCAN } from "./cluster.js";
import { PCA } from "./decomposition.js";
import {
  ElasticNet,
  Lasso,
  LinearRegression,
  LogisticRegression,
  Ridge,
} from "./linear.js";
import {
  NearestNeighbors,
  KNeighborsClassifier,
  KNeighborsRegressor,
  GaussianNB,
} from "./neighbors.js";
import { NamedPredictor, NamedTransformer } from "./named.js";
import { Pipeline, TransformerPipeline } from "./pipeline.js";
import {
  ColumnTransformer,
  LabelEncoder,
  MinMaxScaler,
  OneHotEncoder,
  PolynomialFeatures,
  SimpleImputer,
  StandardScaler,
  Normalizer,
  RobustScaler,
  type ColumnGroup,
} from "./preprocessing.js";
import {
  DecisionTreeClassifier,
  DecisionTreeRegressor,
  RandomForestClassifier,
  RandomForestRegressor,
} from "./tree.js";

const types = {
  KMeans,
  DBSCAN,
  PCA,
  ElasticNet,
  Lasso,
  LinearRegression,
  LogisticRegression,
  Ridge,
  NearestNeighbors,
  KNeighborsClassifier,
  KNeighborsRegressor,
  GaussianNB,
  NamedPredictor,
  NamedTransformer,
  Pipeline,
  TransformerPipeline,
  ColumnTransformer,
  LabelEncoder,
  MinMaxScaler,
  OneHotEncoder,
  PolynomialFeatures,
  SimpleImputer,
  StandardScaler,
  Normalizer,
  RobustScaler,
  DecisionTreeClassifier,
  DecisionTreeRegressor,
  RandomForestClassifier,
  RandomForestRegressor,
};
export type SavedEstimator = InstanceType<(typeof types)[keyof typeof types]>;
type RecordValue = Record<string, unknown>;
function record(value: unknown): asserts value is RecordValue {
  check(
    value !== null && typeof value === "object" && !Array.isArray(value),
    "Invalid model object",
  );
}
function array(value: unknown): asserts value is unknown[] {
  check(Array.isArray(value), "Invalid model array");
}
function vector(value: unknown, length?: number): asserts value is number[] {
  array(value);
  numeric(value as number[], length ?? value.length);
}
function labels(value: unknown): asserts value is Label[] {
  array(value);
  check(unique(value as Label[]).length === value.length, "Duplicate classes");
}
function positive(value: unknown) {
  return integer(value as number, "dimension");
}
function index(value: unknown, n: number) {
  check(integer(value as number, "index", 0) < n, "Index out of range");
}

function pack(model: object): RecordValue {
  const type = Object.keys(types).find(
    (key) => types[key as keyof typeof types] === model.constructor,
  );
  check(type, "Only built-in estimators can be saved");
  const data: RecordValue = { type };
  if (model instanceof LabelEncoder)
    return { ...data, classes_: fitted(model.classes_) };
  check("nFeaturesIn_" in model, "Unknown model");
  data.nFeaturesIn_ = fitted(model.nFeaturesIn_);
  if (model instanceof NamedPredictor) {
    data.featureNamesIn_ = model.featureNamesIn_;
    data.estimator_ = pack(model.estimator);
  } else if (model instanceof NamedTransformer) {
    data.featureNamesIn_ = model.featureNamesIn_;
    data.transformer_ = pack(model.transformer);
  } else if (
    model instanceof Pipeline ||
    model instanceof TransformerPipeline
  ) {
    data.steps_ = fitted(model.steps_).map(pack);
    if (model instanceof Pipeline)
      data.estimator_ = pack(fitted(model.estimator_));
  } else if (model instanceof ColumnTransformer) {
    data.options = model.options;
    data.transformers_ = fitted(model.transformers_).map((g) => ({
      columns: g.columns,
      transformer:
        g.transformer === "passthrough" ? "passthrough" : pack(g.transformer),
    }));
    data.groupCount = model.groups.length;
  } else {
    for (const [key, value] of Object.entries(model)) {
      if (key === "options" || key.endsWith("_")) data[key] = value;
      if (key === "neighbors") {
        record(value);
        data.neighbors = pack(value);
      }
    }
  }
  return data;
}

function validateNode(node: unknown, p: number, k: number) {
  record(node);
  if ("feature" in node) {
    index(node.feature, p);
    check(Number.isFinite(node.threshold), "Invalid threshold");
    validateNode(node.left, p, k);
    validateNode(node.right, p, k);
  } else vector(node.value, k);
}
function validateState(model: SavedEstimator, p: number) {
  if (model instanceof Classifier) labels(model.classes_);
  if (model instanceof ElasticNet || model instanceof Lasso) {
    vector(model.coef_, p);
    check(Number.isFinite(model.intercept_), "Invalid intercept");
    positive(model.nIter_);
    check(typeof model.converged_ === "boolean", "Invalid convergence status");
  } else if (model instanceof RobustScaler) {
    vector(model.center_, p);
    vector(model.scale_, p);
    check(
      model.scale_.every((v) => v > 0),
      "Invalid scale",
    );
  } else if (model instanceof LinearRegression || model instanceof Ridge) {
    vector(model.coef_, p);
    check(Number.isFinite(model.intercept_), "Invalid intercept");
    // Some fitted solvers, including scikit-learn Ridge, omit SVD diagnostics.
    if (model.rank_ !== undefined || model.singular_ !== undefined) {
      vector(model.singular_);
      integer(model.rank_!, "rank", 0);
    }
  } else if (
    model instanceof LogisticRegression ||
    model instanceof GaussianNB
  ) {
    const k = model.classes_!.length;
    if (model instanceof LogisticRegression) {
      check(
        k >= 2 &&
          matrix(fitted(model.coef_), p) &&
          model.coef_!.length === (k === 2 ? 1 : k),
        "Invalid coefficient dimensions",
      );
      vector(model.intercept_, model.coef_!.length);
      integer(model.nIter_!, "nIter", 0);
      check(
        typeof model.converged_ === "boolean",
        "Invalid convergence status",
      );
    } else {
      matrix(fitted(model.theta_), p);
      matrix(fitted(model.var_), p);
      check(
        model.theta_!.length === k &&
          model.var_!.length === k &&
          model.var_!.every((row) => row.every((v) => v > 0)),
        "Invalid distributions",
      );
      vector(model.classCount_, k);
      vector(model.classPrior_, k);
    }
  } else if (model instanceof NearestNeighbors)
    matrix(fitted(model.samples_), p);
  else if (
    model instanceof KNeighborsClassifier ||
    model instanceof KNeighborsRegressor
  ) {
    check(
      model.neighbors instanceof NearestNeighbors &&
        model.neighbors.nFeaturesIn_ === p,
      "Invalid neighbor index",
    );
    const n = model.neighbors.samples_!.length;
    if (model instanceof KNeighborsClassifier) {
      vector(model.codes_, n);
      model.codes_.forEach((v) => index(v, model.classes_!.length));
    } else vector(model.targets_, n);
  } else if ("trees_" in model) {
    const trees = fitted(model.trees_);
    check(Array.isArray(trees) && trees.length, "Expected trees");
    for (const t of trees)
      validateNode(
        t,
        p,
        model instanceof Classifier ? model.classes_!.length : 1,
      );
    vector(model.featureImportances_, p);
  } else if (model instanceof PCA) {
    matrix(fitted(model.components_), p);
    vector(model.mean_, p);
    for (const v of [
      model.singularValues_,
      model.explainedVariance_,
      model.explainedVarianceRatio_,
    ])
      vector(v, model.components_!.length);
  } else if (model instanceof StandardScaler || model instanceof MinMaxScaler) {
    vector(model.scale_, p);
    check(
      model.scale_.every((v) => v > 0),
      "Invalid scale",
    );
    if (model instanceof StandardScaler) {
      vector(model.mean_, p);
      vector(model.var_, p);
    } else {
      vector(model.dataMin_, p);
      vector(model.dataMax_, p);
    }
  } else if (model instanceof SimpleImputer) vector(model.statistics_, p);
  else if (model instanceof OneHotEncoder) {
    check(
      Array.isArray(model.categories_) && model.categories_.length === p,
      "Invalid categories",
    );
    for (const c of model.categories_) labels(c);
  } else if (model instanceof PolynomialFeatures) {
    array(model.powers_);
    for (const term of model.powers_) {
      array(term);
      term.forEach((j) => index(j, p));
    }
  } else if (model instanceof KMeans) {
    matrix(fitted(model.clusterCenters_), p);
    vector(model.labels_);
    model.labels_.forEach((v) => index(v, model.clusterCenters_!.length));
    positive(model.nIter_);
    check(Number.isFinite(model.inertia_), "Invalid inertia");
  } else if (model instanceof DBSCAN) {
    vector(model.labels_);
    array(model.coreSampleIndices_);
    array(model.components_);
    model.coreSampleIndices_.forEach((i) => index(i, model.labels_!.length));
    check(
      model.components_.length === model.coreSampleIndices_.length,
      "Invalid core samples",
    );
    if (model.components_.length) matrix(model.components_, p);
  }
}
function step(value: unknown): Transform<Table> {
  const result = unpack(value);
  check(result instanceof Transform, "Expected a transformer");
  return result;
}
function supervised(model: SavedEstimator) {
  check(
    model instanceof Classifier ||
      model instanceof Regressor ||
      model instanceof Pipeline,
    "Expected a supervised estimator",
  );
  return model;
}
function unpack(value: unknown): SavedEstimator {
  record(value);
  const type = value.type;
  check(
    typeof type === "string" && Object.hasOwn(types, type),
    "Unknown estimator type",
  );
  if (type === "LabelEncoder") {
    labels(value.classes_);
    const model = new LabelEncoder();
    model.classes_ = value.classes_;
    return model;
  }
  const p = positive(value.nFeaturesIn_);
  if (type === "NamedPredictor" || type === "NamedTransformer") {
    array(value.featureNamesIn_);
    check(value.featureNamesIn_.length === p, "Invalid feature name count");
    if (type === "NamedTransformer")
      return new NamedTransformer(
        step(value.transformer_),
        value.featureNamesIn_ as string[],
      );
    return new NamedPredictor<Label>(
      supervised(unpack(value.estimator_)),
      value.featureNamesIn_ as string[],
    );
  }
  if (type === "Pipeline" || type === "TransformerPipeline") {
    array(value.steps_);
    const steps = value.steps_.map(step);
    const templates = steps.map((s) => s.clone());
    let model: Pipeline | TransformerPipeline;
    if (type === "Pipeline") {
      const estimator = supervised(unpack(value.estimator_));
      const pipeline = new Pipeline<Label>(templates, estimator.clone());
      pipeline.estimator_ = estimator;
      model = pipeline;
    } else model = new TransformerPipeline(templates);
    model.nFeaturesIn_ = p;
    model.steps_ = steps;
    return model;
  }
  const options = value.options;
  record(options);
  if (type === "ColumnTransformer") {
    array(value.transformers_);
    const groups: ColumnGroup[] = value.transformers_.map((g) => {
      record(g);
      vector(g.columns);
      g.columns.forEach((j) => index(j, p));
      return {
        columns: g.columns,
        transformer:
          g.transformer === "passthrough" ? "passthrough" : step(g.transformer),
      };
    });
    const count = integer(value.groupCount as number, "groupCount", 0);
    check(groups.length && count <= groups.length, "Invalid column groups");
    const model = new ColumnTransformer(
      groups.slice(0, count),
      options,
    ).clone();
    model.transformers_ = groups;
    model.nFeaturesIn_ = p;
    return model;
  }
  const Constructor =
    types[
      type as Exclude<
        keyof typeof types,
        | "NamedPredictor"
        | "NamedTransformer"
        | "ColumnTransformer"
        | "Pipeline"
        | "TransformerPipeline"
        | "LabelEncoder"
      >
    ];
  const model = new Constructor(options);
  // Restore only fields declared by the built-in class. Data cannot replace methods.
  for (const key of Object.keys(model)) {
    if (key.endsWith("_")) Reflect.set(model, key, value[key]);
  }
  if (
    model instanceof KNeighborsClassifier ||
    model instanceof KNeighborsRegressor
  ) {
    const neighbors = unpack(value.neighbors);
    check(neighbors instanceof NearestNeighbors, "Invalid neighbor state");
    model.neighbors = neighbors;
  }
  validateState(model, p);
  return model;
}

export function saveModel(model: SavedEstimator | Predictor<Label, Table>) {
  return JSON.stringify(
    { format: "sklearn-typescript", version: 1, model: pack(model) },
    (_, v) => {
      check(
        typeof v !== "number" || Number.isFinite(v),
        "Model contains a non-finite value",
      );
      return v;
    },
  );
}
export function loadModel(json: string): SavedEstimator {
  const data: unknown = JSON.parse(json);
  record(data);
  check(
    data.format === "sklearn-typescript" && data.version === 1,
    "Unsupported model format or version",
  );
  return unpack(data.model);
}
export function loadPredictor(json: string): Predictor<Label, Table> {
  const model = loadModel(json);
  check(
    !(model instanceof NamedPredictor),
    "Use loadNamedPredictor for a model with named features",
  );
  return supervised(model);
}
export function loadNamedPredictor(json: string): NamedPredictor {
  const model = loadModel(json);
  check(model instanceof NamedPredictor, "Expected a named predictor");
  return model;
}
export function loadTransformer(json: string): Transform<Table> {
  const model = loadModel(json);
  check(model instanceof Transform, "Expected a positional transformer");
  return model;
}
export function loadNamedTransformer(json: string): NamedTransformer {
  const model = loadModel(json);
  check(model instanceof NamedTransformer, "Expected a named transformer");
  return model;
}
