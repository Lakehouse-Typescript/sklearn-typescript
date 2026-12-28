import { Classifier, Regressor } from "./base.js";
import {
  argmax,
  check,
  columns,
  encode,
  euclidean,
  finite,
  fitted,
  integer,
  matrix,
  mean,
  numeric,
  softmax,
  zeros,
  type Label,
  type Matrix,
} from "./core.js";

export interface NeighborOptions {
  nNeighbors?: number;
  weights?: "uniform" | "distance";
  metric?: "euclidean" | "manhattan";
}
function manhattanDistance(a: readonly number[], b: readonly number[]) {
  let sum = 0;
  for (let j = 0; j < a.length; j++) sum += Math.abs(a[j] - b[j]);
  return sum;
}

// For small k, insert directly into the two result arrays. Strict comparisons
// keep earlier training rows first when several candidates are equally close.
function nearestFew(
  samples: Matrix,
  row: readonly number[],
  k: number,
  manhattan: boolean,
) {
  const distances: number[] = [],
    indices: number[] = [];
  for (let i = 0; i < samples.length; i++) {
    const d = manhattan
      ? manhattanDistance(row, samples[i])
      : euclidean(row, samples[i]);
    if (i >= k && d >= distances[k - 1]) continue;
    let j = Math.min(i, k - 1);
    while (j > 0 && d < distances[j - 1]) {
      distances[j] = distances[j - 1];
      indices[j] = indices[j - 1];
      j--;
    }
    distances[j] = d;
    indices[j] = i;
  }
  return { distances, indices };
}

export class NearestNeighbors {
  samples_?: number[][];
  nFeaturesIn_?: number;
  constructor(readonly options: NeighborOptions = {}) {}
  clone() {
    return new NearestNeighbors({ ...this.options });
  }
  fit(x: Matrix) {
    const p = matrix(x);
    integer(this.options.nNeighbors ?? 5, "nNeighbors");
    check(
      ["euclidean", "manhattan"].includes(this.options.metric ?? "euclidean"),
      "Unknown neighbor metric",
    );
    check(
      ["uniform", "distance"].includes(this.options.weights ?? "uniform"),
      "Unknown neighbor weights",
    );
    this.samples_ = x.map((row) => [...row]);
    this.nFeaturesIn_ = p;
    return this;
  }
  kneighbors(x: Matrix, nNeighbors = this.options.nNeighbors ?? 5) {
    const samples = fitted(this.samples_);
    matrix(x, fitted(this.nFeaturesIn_));
    check(
      integer(nNeighbors, "nNeighbors") <= samples.length,
      "nNeighbors exceeds training sample count",
    );
    const distances: number[][] = [],
      indices: number[][] = [];
    const manhattan = this.options.metric === "manhattan";
    for (const row of x) {
      if (nNeighbors <= 16) {
        const nearest = nearestFew(samples, row, nNeighbors, manhattan);
        distances.push(nearest.distances);
        indices.push(nearest.indices);
        continue;
      }
      const nearest: { index: number; distance: number }[] = [];
      const trim = () => {
        nearest.sort((a, b) => a.distance - b.distance);
        nearest.length = nNeighbors;
        return nearest[nNeighbors - 1].distance;
      };
      let cutoff: number | undefined;
      for (let index = 0; index < samples.length; index++) {
        const other = samples[index];
        const distance = manhattan
          ? manhattanDistance(row, other)
          : euclidean(row, other);
        // Stable sorting retains the earliest training samples at equal distances.
        if (cutoff !== undefined && distance >= cutoff) continue;
        nearest.push({ index, distance });
        if (nearest.length === 2 * nNeighbors) cutoff = trim();
      }
      trim();
      indices.push(nearest.map((item) => item.index));
      distances.push(nearest.map((item) => item.distance));
    }
    return { distances, indices };
  }
  /** @internal */
  aggregate(x: Matrix, values: number[], k?: number) {
    const { distances, indices } = this.kneighbors(x);
    return indices.map((order, i) => {
      const d = distances[i],
        acc = zeros(k ?? 1);
      const weight = (j: number) =>
        this.options.weights !== "distance" || d[j] === d[0] ? 1 : d[0] / d[j];
      let total = 0;
      for (let j = 0; j < order.length; j++) {
        const w = weight(j);
        total += w;
        const value = values[order[j]];
        if (k) acc[value] += w;
        else acc[0] += value * w;
      }
      // Large finite targets can overflow the sum before division by total.
      if (!k && !Number.isFinite(acc[0])) {
        let scale = 0, sum = 0;
        for (const index of order) scale = Math.max(scale, Math.abs(values[index]));
        for (let j = 0; j < order.length; j++)
          sum += (values[order[j]] / scale) * weight(j);
        return [(sum / total) * scale];
      }
      for (let j = 0; j < acc.length; j++) acc[j] /= total;
      return acc;
    });
  }
}
export class KNeighborsClassifier<
  T extends Label = Label,
> extends Classifier<T> {
  neighbors: NearestNeighbors;
  codes_?: number[];
  constructor(readonly options: NeighborOptions = {}) {
    super();
    this.neighbors = new NearestNeighbors(options);
  }
  clone() {
    return new KNeighborsClassifier<T>({ ...this.options });
  }
  fit(x: Matrix, y: readonly T[]) {
    const { classes, codes } = encode(y, x.length);
    this.neighbors.fit(x);
    this.nFeaturesIn_ = fitted(this.neighbors.nFeaturesIn_);
    this.classes_ = classes;
    this.codes_ = codes;
    return this;
  }
  kneighbors(x: Matrix, k?: number) {
    return this.neighbors.kneighbors(x, k);
  }
  predictProba(x: Matrix) {
    return this.neighbors.aggregate(
      x,
      fitted(this.codes_),
      fitted(this.classes_).length,
    );
  }
}
export class KNeighborsRegressor extends Regressor {
  neighbors: NearestNeighbors;
  targets_?: number[];
  constructor(readonly options: NeighborOptions = {}) {
    super();
    this.neighbors = new NearestNeighbors(options);
  }
  clone() {
    return new KNeighborsRegressor({ ...this.options });
  }
  fit(x: Matrix, y: readonly number[]) {
    numeric(y, x.length);
    this.neighbors.fit(x);
    this.nFeaturesIn_ = fitted(this.neighbors.nFeaturesIn_);
    this.targets_ = [...y];
    return this;
  }
  kneighbors(x: Matrix, k?: number) {
    return this.neighbors.kneighbors(x, k);
  }
  predict(x: Matrix) {
    return this.neighbors.aggregate(x, fitted(this.targets_)).map((v) => v[0]);
  }
}

function variance(values: number[]) {
  const m = mean(values);
  return mean(values.map((v) => (v - m) ** 2));
}
export class GaussianNB<T extends Label = Label> extends Classifier<T> {
  theta_?: number[][];
  var_?: number[][];
  classPrior_?: number[];
  classCount_?: number[];
  constructor(readonly options: { varSmoothing?: number } = {}) {
    super();
  }
  clone() {
    return new GaussianNB<T>({ ...this.options });
  }
  fit(x: Matrix, y: readonly T[]) {
    const p = matrix(x),
      { classes, codes } = encode(y, x.length);
    const smoothing = finite(this.options.varSmoothing ?? 1e-9, "varSmoothing");
    check(smoothing >= 0, "varSmoothing must be nonnegative");
    const vars = columns(x).map(variance);
    const epsilon = vars[argmax(vars)] * smoothing;
    const groups = classes.map(() => [] as (readonly number[])[]);
    codes.forEach((v, i) => groups[v].push(x[i]));
    const sets = groups.map(columns);
    this.theta_ = sets.map((cols) => cols.map(mean));
    this.var_ = sets.map((cols) =>
      cols.map((c) => variance(c) + epsilon || Number.EPSILON),
    );
    this.classCount_ = groups.map((g) => g.length);
    this.classPrior_ = this.classCount_.map((v) => v / x.length);
    this.classes_ = classes;
    this.nFeaturesIn_ = p;
    return this;
  }
  predictProba(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      softmax(
        this.theta_!.map((m, c) => {
          let s = Math.log(this.classPrior_![c]);
          for (let j = 0; j < m.length; j++) {
            const v = this.var_![c][j];
            s -= (Math.log(2 * Math.PI * v) + (row[j] - m[j]) ** 2 / v) / 2;
          }
          return s;
        }),
      ),
    );
  }
}
