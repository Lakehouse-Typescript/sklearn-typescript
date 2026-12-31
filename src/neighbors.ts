import { Classifier, Regressor } from "./base.js";
import {
  argmax,
  check,
  columns,
  compensatedAverage,
  encode,
  euclidean,
  finite,
  fitted,
  integer,
  matrix,
  mean,
  normScale,
  numeric,
  scaledDistance,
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

function nearestMany(
  samples: Matrix,
  row: readonly number[],
  k: number,
  metric: typeof euclidean,
) {
  const nearest: { index: number; distance: number }[] = [];
  const trim = () => {
    nearest.sort((a, b) => a.distance - b.distance);
    nearest.length = k;
    return nearest[k - 1].distance;
  };
  let cutoff: number | undefined;
  for (let index = 0; index < samples.length; index++) {
    const distance = metric(row, samples[index]);
    // Stable sorting retains the earliest training samples at equal distances.
    if (cutoff !== undefined && distance >= cutoff) {
      continue;
    }
    nearest.push({ index, distance });
    if (nearest.length === 2 * k) {
      cutoff = trim();
    }
  }
  trim();
  return {
    indices: nearest.map((item) => item.index),
    distances: nearest.map((item) => item.distance),
  };
}

function neighborSearch(
  model: NearestNeighbors,
  x: Matrix,
  k = model.options.nNeighbors ?? 5,
) {
  const samples = fitted(model.samples_);
  matrix(x, fitted(model.nFeaturesIn_));
  check(
    integer(k, "nNeighbors") <= samples.length,
    "nNeighbors exceeds training sample count",
  );
  const manhattan = model.options.metric === "manhattan";
  const metric = manhattan ? manhattanDistance : euclidean;
  return (row: readonly number[]) => {
    const { distances, indices } =
      k <= 16
        ? nearestFew(samples, row, k, manhattan)
        : nearestMany(samples, row, k, metric);
    let scaled: number[] | undefined;
    if (distances[k - 1] === Infinity) {
      // The cutoff may have discarded closer rows that also rounded to Infinity.
      // Keep the finite prefix intact, since scaling can erase tiny distances.
      const wide = nearestMany(samples, row, k, (a, b) =>
        scaledDistance(a, b, manhattan),
      );
      scaled = wide.distances;
      for (let j = distances.indexOf(Infinity); j < k; j++) {
        indices[j] = wide.indices[j];
      }
    }
    return { distances, indices, scaled };
  };
}

function relativeWeight(d: number[], scaled: number[] | undefined, j: number) {
  if (scaled && d[j] === Infinity) {
    const first = d[0] === Infinity ? scaled[0] : d[0] / normScale;
    return first / scaled[j];
  }
  return d[j] === d[0] ? 1 : d[0] / d[j];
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
    const search = neighborSearch(this, x, nNeighbors);
    const distances: number[][] = [],
      indices: number[][] = [];
    for (const row of x) {
      const nearest = search(row);
      distances.push(nearest.distances);
      indices.push(nearest.indices);
    }
    return { distances, indices };
  }
  /** @internal */
  aggregate(x: Matrix, values: number[], classes?: number) {
    const search = neighborSearch(this, x);
    const weighted = this.options.weights === "distance";
    return x.map((row) => {
      const { distances: d, indices, scaled } = search(row);
      const acc = zeros(classes ?? indices.length);
      let total = 0,
        low = Infinity,
        high = -Infinity;
      for (let j = 0; j < indices.length; j++) {
        if (weighted && d[0] === 0 && d[j] !== 0) {
          break;
        }
        const w = weighted ? relativeWeight(d, scaled, j) : 1;
        total += w;
        const value = values[indices[j]];
        if (classes) {
          acc[value] += w;
          continue;
        }
        low = Math.min(low, value);
        high = Math.max(high, value);
        acc[j] = value * w;
        if (w < 2 ** -1022) {
          // A subnormal or zero ratio can still matter for a large target.
          // Shift both distances toward the middle before applying the weight.
          const far = d[j] === Infinity ? scaled![j] : d[j] / normScale;
          const ratio = (d[0] * normScale) / far;
          acc[j] = ((value / normScale) * ratio) / normScale;
        }
      }
      if (!classes) {
        // A rounded sum of weights can push the quotient past a finite endpoint.
        const average = compensatedAverage(acc, total);
        return [Math.max(low, Math.min(high, average))];
      }
      for (let j = 0; j < acc.length; j++) {
        acc[j] /= total;
      }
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
