import { Transform } from "./base.js";
import {
  aligned,
  check,
  type Label,
  type Predictor,
  type Table,
} from "./core.js";

/** The subset of arrow-typescript Table and RecordBatch used for projection. */
export interface NamedColumns {
  readonly numRows: number;
  readonly schema: {
    readonly fields: readonly {
      readonly name: string;
      readonly type: unknown;
    }[];
  };
  getChildAt(index: number): {
    readonly length: number;
    get(row: number): unknown;
  } | null;
}

export type NamedInput = NamedColumns | readonly object[];

// Vector.get() returns the value, even when several rows share one physical run.
function scalarType(type: unknown): unknown {
  let seen: Set<object> | undefined;
  while (type && typeof type === "object" && "kind" in type && type.kind === "runEndEncoded") {
    const fields = "fields" in type && type.fields;
    if (!Array.isArray(fields) || fields.length !== 2 || fields[0]?.nullable !== false ||
        !["int16", "int32", "int64"].includes(fields[0].type) || seen?.has(type)) return undefined;
    (seen ??= new Set()).add(type);
    type = fields[1]?.type;
  }
  return type;
}

const scalarTypes = new Set([
  "null",
  "bool",
  "utf8",
  "largeUtf8",
  "utf8View",
  "int8",
  "uint8",
  "int16",
  "uint16",
  "int32",
  "uint32",
  "int64",
  "uint64",
  "float16",
  "float32",
  "float64",
]);

function reader(input: NamedInput, names: readonly string[]) {
  if (Array.isArray(input)) {
    return {
      length: input.length,
      get(i: number, j: number) {
        const row: unknown = input[i];
        check(
          row !== null && typeof row === "object" && !Array.isArray(row),
          "Expected named records",
        );
        const name = names[j];
        if (!Object.hasOwn(row, name))
          throw new RangeError(`Missing column "${name}" at row ${i}`);
        return (row as Record<string, unknown>)[name];
      },
    };
  }
  const table = input as NamedColumns;
  check(
    Number.isSafeInteger(table?.numRows) &&
      table.numRows >= 0 &&
      Array.isArray(table.schema?.fields) &&
      typeof table.getChildAt === "function",
    "Expected named records or an Arrow table or record batch",
  );
  const positions = new Map<string, number>();
  table.schema.fields.forEach(({ name }, i) => {
    if (positions.has(name)) throw new RangeError(`Duplicate column "${name}"`);
    positions.set(name, i);
  });
  const columns = names.map((name) => {
    const index = positions.get(name);
    if (index === undefined) throw new RangeError(`Missing column "${name}"`);
    const type = scalarType(table.schema.fields[index].type);
    // A decimal or timestamp can return a bigint too, but its scale or unit matters.
    check(
      typeof type === "string" && scalarTypes.has(type),
      `Unsupported Arrow type for column "${name}"`,
    );
    const column = table.getChildAt(index);
    check(
      column?.length === table.numRows && typeof column.get === "function",
      `Invalid Arrow column "${name}"`,
    );
    return column;
  });
  return {
    length: table.numRows,
    get: (i: number, j: number) => columns[j].get(i),
  };
}

function scalar(value: unknown, name: string, row: number): Label | null {
  if (value === null || typeof value === "string" || typeof value === "boolean")
    return value;
  if (typeof value === "bigint") value = Number(value);
  if (typeof value === "number") {
    if (Number.isInteger(value) && !Number.isSafeInteger(value))
      throw new RangeError(`Unsafe integer in column "${name}" at row ${row}`);
    if (Number.isFinite(value) || Number.isNaN(value)) return value;
  }
  throw new RangeError(`Invalid value in column "${name}" at row ${row}`);
}

function project(
  input: NamedInput,
  features: readonly string[],
  target?: string | readonly Label[],
) {
  if (typeof target === "string")
    check(
      target.length && !features.includes(target),
      "Choose a target column distinct from the features",
    );
  const source = reader(
    input,
    typeof target === "string" ? [...features, target] : features,
  );
  if (target !== undefined && typeof target !== "string")
    aligned(target, source.length);
  const x = new Array<(Label | null)[]>(source.length);
  const y: Label[] = [];
  for (let i = 0; i < source.length; i++) {
    const row = new Array<Label | null>(features.length);
    for (let j = 0; j < features.length; j++)
      row[j] = scalar(source.get(i, j), features[j], i);
    x[i] = row;
    if (target !== undefined) {
      const value =
        typeof target === "string"
          ? scalar(source.get(i, features.length), target, i)
          : scalar(target[i], "target", i);
      if (value === null || Number.isNaN(value))
        throw new RangeError(`Missing target at row ${i}`);
      y.push(value);
    }
  }
  return { x, y };
}

type Estimator<T extends Label> = Predictor<T, Table> & {
  readonly nFeaturesIn_?: number;
};

function orderedFeatures(
  features: readonly string[],
  width: number | undefined,
) {
  check(
    Array.isArray(features) && features.length > 0,
    "Choose at least one feature",
  );
  const names = new Set<string>();
  for (const name of features) {
    check(
      typeof name === "string" && name.length > 0,
      "Expected a nonempty feature name",
    );
    check(!names.has(name), `Duplicate feature "${name}"`);
    names.add(name);
  }
  check(
    width === undefined || width === features.length,
    "Feature names must match the fitted estimator width",
  );
  return Object.freeze([...features]);
}

/** Bind a preprocessor to named records or Arrow columns and produce a numeric matrix. */
export class NamedTransformer {
  readonly featureNamesIn_: readonly string[];
  constructor(
    readonly transformer: Transform<Table>,
    features: readonly string[],
  ) {
    check(
      transformer instanceof Transform,
      "Expected a positional transformer",
    );
    this.featureNamesIn_ = orderedFeatures(features, transformer.nFeaturesIn_);
  }
  get nFeaturesIn_() {
    return this.transformer.nFeaturesIn_;
  }
  clone(): NamedTransformer {
    return new NamedTransformer(this.transformer.clone(), this.featureNamesIn_);
  }
  getFeatureNamesOut() {
    return this.transformer.getFeatureNamesOut(this.featureNamesIn_);
  }
  fit(input: NamedInput) {
    this.transformer.fit(project(input, this.featureNamesIn_).x);
    return this;
  }
  fitTransform(input: NamedInput) {
    return this.transformer.fitTransform(
      project(input, this.featureNamesIn_).x,
    );
  }
  transform(input: NamedInput) {
    const { x } = project(input, this.featureNamesIn_);
    return !x.length && this.nFeaturesIn_ !== undefined
      ? []
      : this.transformer.transform(x);
  }
}

/** Bind a supervised estimator to an explicit, ordered set of feature names. */
export class NamedPredictor<T extends Label = Label> {
  readonly featureNamesIn_: readonly string[];
  constructor(
    readonly estimator: Estimator<T>,
    features: readonly string[],
  ) {
    check(
      !(estimator instanceof NamedPredictor) &&
        (estimator?.task === "classification" ||
          estimator?.task === "regression"),
      "Expected a positional supervised estimator",
    );
    this.featureNamesIn_ = orderedFeatures(features, estimator.nFeaturesIn_);
  }
  get task() {
    return this.estimator.task;
  }
  get classes_() {
    return this.estimator.classes_;
  }
  get nFeaturesIn_() {
    return this.estimator.nFeaturesIn_;
  }
  clone(): NamedPredictor<T> {
    return new NamedPredictor(this.estimator.clone(), this.featureNamesIn_);
  }
  fit(input: NamedInput, target: string | readonly T[]) {
    const { x, y } = project(input, this.featureNamesIn_, target);
    this.estimator.fit(x, y as T[]);
    return this;
  }
  predict(input: NamedInput): T[] {
    const { x } = project(input, this.featureNamesIn_);
    return !x.length && this.nFeaturesIn_ !== undefined
      ? []
      : this.estimator.predict(x);
  }
  predictProba(input: NamedInput): number[][] {
    check(
      this.task === "classification" && this.estimator.predictProba,
      "The estimator must support predictProba",
    );
    const { x } = project(input, this.featureNamesIn_);
    return !x.length && this.nFeaturesIn_ !== undefined
      ? []
      : this.estimator.predictProba(x);
  }
  score(input: NamedInput, target: string | readonly T[]) {
    const { x, y } = project(input, this.featureNamesIn_, target);
    return this.estimator.score(x, y as T[]);
  }
}
