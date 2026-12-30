import { Transform } from "./base.js";
import {
  check,
  columns,
  finite,
  fitted,
  integer,
  matrix,
  mean,
  range,
  shape,
  unique,
  zeros,
  type Label,
  type Matrix,
  type Table,
  type Transformer,
} from "./core.js";

export class StandardScaler extends Transform {
  mean_?: number[];
  var_?: number[];
  scale_?: number[];
  constructor(
    readonly options: { withMean?: boolean; withStd?: boolean } = {},
  ) {
    super();
  }
  clone() {
    return new StandardScaler({ ...this.options });
  }
  fit(x: Matrix) {
    const p = matrix(x),
      cols = columns(x);
    const means = cols.map(mean);
    const vars = cols.map((col, j) => {
      // A rounded mean can leave a nonzero mean residual for offset features.
      let residual = 0;
      for (let i = 0; i < col.length; i++) {
        const delta = col[i] - means[j];
        residual += delta;
        col[i] = delta * delta;
      }
      return Math.max(0, mean(col) - (residual / col.length) ** 2);
    });
    this.mean_ = means;
    this.var_ = vars;
    this.scale_ = vars.map((v, j) => {
      const error = x.length * Number.EPSILON;
      return v <= error * v + (error * means[j]) ** 2 ? 1 : Math.sqrt(v);
    });
    this.nFeaturesIn_ = p;
    return this;
  }
  private apply(x: Matrix, inverse: boolean) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      row.map((v, j) => {
        const m = this.options.withMean === false ? 0 : this.mean_![j];
        const s = this.options.withStd === false ? 1 : this.scale_![j];
        return inverse ? v * s + m : (v - m) / s;
      }),
    );
  }
  transform(x: Matrix) {
    return this.apply(x, false);
  }
  inverseTransform(x: Matrix) {
    return this.apply(x, true);
  }
}

// For a range wider than Number.MAX_VALUE, work with its half-span and
// interpolate between the endpoints. The fitted scale alone can be subnormal.
function wideRange(
  value: number,
  a: number,
  b: number,
  low: number,
  high: number,
) {
  const w = (value / 2 - a / 2) / (b / 2 - a / 2);
  return (1 - w) * low + w * high;
}
export class MinMaxScaler extends Transform {
  dataMin_?: number[];
  dataMax_?: number[];
  scale_?: number[];
  constructor(
    readonly options: {
      featureRange?: readonly [number, number];
      clip?: boolean;
    } = {},
  ) {
    super();
  }
  clone() {
    return new MinMaxScaler({ ...this.options });
  }
  fit(x: Matrix) {
    const p = matrix(x);
    const [low, high] = this.options.featureRange ?? [0, 1];
    check(
      finite(low, "low") < finite(high, "high"),
      "Expected an increasing featureRange",
    );
    const mins = [...x[0]],
      maxes = [...x[0]];
    for (let i = 1; i < x.length; i++) {
      const row = x[i];
      for (let j = 0; j < p; j++) {
        mins[j] = Math.min(mins[j], row[j]);
        maxes[j] = Math.max(maxes[j], row[j]);
      }
    }
    const scales = maxes.map((v, j) => {
      // Match scikit-learn's float64 threshold for near-constant features.
      const span = v - mins[j];
      const scale =
        !Number.isFinite(span) || !Number.isFinite(high - low)
          ? (high / 2 - low / 2) / (v / 2 - mins[j] / 2)
          : (high - low) / (span < 10 * Number.EPSILON ? 1 : span);
      check(
        Number.isFinite(scale) && scale > 0,
        "Expected a finite positive feature scale",
      );
      return scale;
    });
    this.dataMin_ = mins;
    this.dataMax_ = maxes;
    this.scale_ = scales;
    this.nFeaturesIn_ = p;
    return this;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    const [low, high] = this.options.featureRange ?? [0, 1];
    return x.map((row) =>
      row.map((v, j) => {
        const min = this.dataMin_![j],
          max = this.dataMax_![j],
          scale = this.scale_![j];
        const delta = v - min;
        const z =
          !Number.isFinite(max - min) || !Number.isFinite(high - low)
            ? wideRange(v, min, max, low, high)
            : (Number.isFinite(delta)
                ? delta * scale
                : (v / 2 - min / 2) * (2 * scale)) + low;
        return this.options.clip ? Math.min(high, Math.max(low, z)) : z;
      }),
    );
  }
  inverseTransform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    const [low, high] = this.options.featureRange ?? [0, 1];
    return x.map((row) =>
      row.map((v, j) => {
        const min = this.dataMin_![j],
          max = this.dataMax_![j],
          scale = this.scale_![j];
        if (!Number.isFinite(max - min) || !Number.isFinite(high - low))
          return wideRange(v, low, high, min, max);
        const delta = (v - low) / scale;
        return Number.isFinite(delta)
          ? delta + min
          : 2 * ((v / 2 - low / 2) / scale + min / 2);
      }),
    );
  }
}

export class SimpleImputer extends Transform<Table> {
  statistics_?: number[];
  constructor(
    readonly options: {
      strategy?: "mean" | "median" | "most_frequent" | "constant";
      fillValue?: number;
    } = {},
  ) {
    super();
  }
  clone() {
    return new SimpleImputer({ ...this.options });
  }
  private clean(x: Table, p?: number) {
    shape(x, p);
    return x.map((row) =>
      row.map((v) =>
        v === null || Number.isNaN(v) ? NaN : finite(v as number, "Feature"),
      ),
    );
  }
  fit(x: Table) {
    const cols = columns(this.clean(x));
    const strategy = this.options.strategy ?? "mean";
    this.statistics_ = cols.map((col) => {
      if (strategy === "constant")
        return finite(this.options.fillValue ?? 0, "fillValue");
      const values = col.filter(Number.isFinite);
      check(values.length, "Provide a constant for a fully missing feature");
      if (strategy === "mean") return mean(values);
      values.sort((a, b) => a - b);
      if (strategy === "median") {
        const mid = Math.floor(values.length / 2);
        if (values.length % 2) return values[mid];
        const a = values[mid - 1],
          b = values[mid];
        return Number.isFinite(a + b) ? (a + b) / 2 : a / 2 + b / 2;
      }
      check(strategy === "most_frequent", "Invalid imputation strategy");
      let best = values[0],
        count = 0,
        run = 0;
      values.forEach((v, i) => {
        run = values[i - 1] === v ? run + 1 : 1;
        if (run > count) {
          best = v;
          count = run;
        }
      });
      return best;
    });
    this.nFeaturesIn_ = cols.length;
    return this;
  }
  transform(x: Table) {
    return this.clean(x, fitted(this.nFeaturesIn_)).map((row) =>
      row.map((v, j) => (Number.isNaN(v) ? this.statistics_![j] : v)),
    );
  }
}
export class OneHotEncoder extends Transform<Table> {
  categories_?: Label[][];
  constructor(
    readonly options: {
      handleUnknown?: "error" | "ignore";
      drop?: "first" | "if_binary";
    } = {},
  ) {
    super();
  }
  clone() {
    return new OneHotEncoder({ ...this.options });
  }
  fit(x: Table) {
    const p = shape(x);
    this.categories_ = range(p).map((j) =>
      unique(x.map((row) => row[j] as Label)),
    );
    this.nFeaturesIn_ = p;
    return this;
  }
  private offset(c: Label[]) {
    return Number(
      this.options.drop === "first" ||
        (this.options.drop === "if_binary" && c.length === 2),
    );
  }
  transform(x: Table) {
    shape(x, fitted(this.nFeaturesIn_));
    // Map each category straight to its output position and allocate one row.
    let width = 0;
    const maps = this.categories_!.map((c) => {
      const index = new Map<Label, number>(),
        start = this.offset(c);
      c.forEach((v, i) => index.set(v, i < start ? -1 : width++));
      return index;
    });
    return x.map((row) => {
      const out = zeros(width);
      for (let j = 0; j < row.length; j++) {
        const idx = maps[j].get(row[j] as Label);
        if (idx === undefined)
          check(
            this.options.handleUnknown === "ignore",
            `Unknown category at column ${j}`,
          );
        else if (idx >= 0) out[idx] = 1;
      }
      return out;
    });
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    const cats = fitted(this.categories_);
    const input = super.getFeatureNamesOut(names);
    return cats.flatMap((c, j) =>
      c.slice(this.offset(c)).map((v) => input[j] + "_" + v),
    );
  }
}

export class LabelEncoder<T extends Label = Label> {
  classes_?: T[];
  fit(y: readonly T[]) {
    this.classes_ = unique(y);
    return this;
  }
  transform(y: readonly T[]) {
    const map = new Map(fitted(this.classes_).map((v, i) => [v, i]));
    return y.map((v) => {
      const i = map.get(v);
      check(i !== undefined, "Unknown label");
      return i;
    });
  }
  fitTransform(y: readonly T[]) {
    return this.fit(y).transform(y);
  }
  inverseTransform(y: readonly number[]) {
    const labels = fitted(this.classes_);
    return y.map((i) => {
      check(integer(i, "index", 0) < labels.length, "Unknown label index");
      return labels[i];
    });
  }
}

export class PolynomialFeatures extends Transform {
  powers_?: number[][];
  constructor(
    readonly options: {
      degree?: number;
      includeBias?: boolean;
      interactionOnly?: boolean;
    } = {},
  ) {
    super();
  }
  clone() {
    return new PolynomialFeatures({ ...this.options });
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    const input = super.getFeatureNamesOut(names);
    return fitted(this.powers_).map((term) => {
      const factors: string[] = [];
      for (let i = 0; i < term.length;) {
        const start = i,
          col = term[i++];
        while (i < term.length && term[i] === col) i++;
        factors.push(input[col] + (i - start === 1 ? "" : "^" + (i - start)));
      }
      return factors.join(" ") || "1";
    });
  }
  fit(x: Matrix) {
    const p = matrix(x),
      d = integer(this.options.degree ?? 2, "degree", 0);
    const powers: number[][] = this.options.includeBias === false ? [] : [[]];
    let level: number[][] = [[]];
    for (let k = 1; k <= d && level.length; k++) {
      const next: number[][] = [];
      for (const prev of level) {
        const start = prev.length
          ? prev[prev.length - 1] + Number(!!this.options.interactionOnly)
          : 0;
        for (let j = start; j < p; j++) next.push([...prev, j]);
      }
      for (const term of next) powers.push(term);
      level = next;
    }
    check(powers.length, "Choose a positive degree or includeBias");
    this.powers_ = powers;
    this.nFeaturesIn_ = p;
    return this;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      this.powers_!.map((js) => js.reduce((a, j) => a * row[j], 1)),
    );
  }
}

export interface ColumnGroup {
  columns: readonly number[];
  transformer: Transformer<Table> | Transformer<Matrix> | "passthrough";
}
export class ColumnTransformer extends Transform<Table> {
  transformers_?: ColumnGroup[];
  constructor(
    readonly groups: readonly ColumnGroup[],
    readonly options: { remainder?: "drop" | "passthrough" } = {},
  ) {
    super();
  }
  clone(): ColumnTransformer {
    return new ColumnTransformer(
      this.groups.map((g) => ({
        columns: [...g.columns],
        transformer:
          g.transformer === "passthrough"
            ? g.transformer
            : g.transformer.clone(),
      })),
      { ...this.options },
    );
  }
  private select(x: Table, js: readonly number[]) {
    return x.map((row) => js.map((j) => row[j]));
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    const input = super.getFeatureNamesOut(names);
    return fitted(this.transformers_).flatMap(({ columns, transformer }) => {
      const selected = columns.map((j) => input[j]);
      if (transformer === "passthrough") return selected;
      check(
        transformer.getFeatureNamesOut,
        "Expected a transformer with output names",
      );
      return transformer.getFeatureNamesOut(selected);
    });
  }
  fit(x: Table) {
    const p = shape(x),
      groups = [...this.clone().groups],
      used = new Set<number>();
    for (const g of groups) {
      check(g.columns.length, "Choose at least one column per group");
      for (const j of g.columns) {
        check(integer(j, "column", 0) < p, "Column out of bounds");
        used.add(j);
      }
      const data = this.select(x, g.columns);
      if (g.transformer === "passthrough") matrix(data as Matrix);
      else g.transformer.fit(data as Matrix);
    }
    if (this.options.remainder === "passthrough") {
      const rest = range(p).filter((j) => !used.has(j));
      if (rest.length) {
        matrix(this.select(x, rest) as Matrix);
        groups.push({ columns: rest, transformer: "passthrough" });
      }
    }
    check(groups.length, "Choose at least one output column");
    this.transformers_ = groups;
    this.nFeaturesIn_ = p;
    return this;
  }
  transform(x: Table) {
    shape(x, fitted(this.nFeaturesIn_));
    const out = x.map((): number[] => []);
    for (const g of this.transformers_!) {
      const data = this.select(x, g.columns) as Matrix;
      const block =
        g.transformer === "passthrough" ? data : g.transformer.transform(data);
      if (g.transformer === "passthrough") matrix(block);
      block.forEach((row, i) => {
        for (const v of row) out[i].push(v);
      });
    }
    return out;
  }
}

function quantile(sorted: number[], fraction: number) {
  const position = fraction * (sorted.length - 1);
  const i = Math.floor(position);
  const a = sorted[i],
    b = sorted[Math.ceil(position)],
    w = position - i;
  const span = b - a;
  if (!Number.isFinite(span)) return a * (1 - w) + b * w;
  return w < 0.5 ? a + w * span : b - (1 - w) * span;
}
export class RobustScaler extends Transform {
  center_?: number[];
  scale_?: number[];
  constructor(
    readonly options: {
      quantileRange?: readonly [number, number];
      withCentering?: boolean;
      withScaling?: boolean;
    } = {},
  ) {
    super();
  }
  clone() {
    return new RobustScaler({ ...this.options });
  }
  fit(x: Matrix) {
    const p = matrix(x),
      [low, high] = this.options.quantileRange ?? [25, 75];
    check(
      low >= 0 && high <= 100 && low < high,
      "Choose increasing percentiles from 0 to 100",
    );
    const sorted = columns(x).map((col) => col.sort((a, b) => a - b));
    this.center_ = sorted.map((c) =>
      this.options.withCentering === false ? 0 : quantile(c, 0.5),
    );
    this.scale_ = sorted.map((c) => {
      if (this.options.withScaling === false) return 1;
      const span = quantile(c, high / 100) - quantile(c, low / 100);
      return span < 10 * Number.EPSILON ? 1 : span;
    });
    this.nFeaturesIn_ = p;
    return this;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      row.map((v, j) => (v - this.center_![j]) / this.scale_![j]),
    );
  }
  inverseTransform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      row.map((v, j) => v * this.scale_![j] + this.center_![j]),
    );
  }
}
export class Normalizer extends Transform {
  constructor(readonly options: { norm?: "l1" | "l2" | "max" } = {}) {
    super();
  }
  clone() {
    return new Normalizer({ ...this.options });
  }
  fit(x: Matrix) {
    check(
      ["l1", "l2", "max"].includes(this.options.norm ?? "l2"),
      "Unknown norm",
    );
    this.nFeaturesIn_ = matrix(x);
    return this;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) => {
      const scale = row.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
      if (!scale) return [...row];
      const scaled = row.map((v) => v / scale);
      const norm =
        this.options.norm === "max"
          ? 1
          : this.options.norm === "l1"
            ? scaled.reduce((s, v) => s + Math.abs(v), 0)
            : Math.sqrt(scaled.reduce((s, v) => s + v * v, 0));
      return scaled.map((v) => v / norm);
    });
  }
}
