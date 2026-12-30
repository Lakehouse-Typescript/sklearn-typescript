import { Transform } from "./base.js";
import {
  argmax,
  check,
  columns,
  distance2,
  encode,
  euclidean,
  finite,
  fitted,
  integer,
  matrix,
  mean,
  Random,
  range,
  sum,
  zeros,
  type Matrix,
  type Label,
} from "./core.js";

function initialize(x: Matrix, k: number, rng: Random) {
  const centers = [[...x[Math.floor(rng.uniform() * x.length)]]];
  let distances = x.map((r) => distance2(r, centers[0]));
  const trials = 2 + Math.floor(Math.log(k));
  while (centers.length < k) {
    let best = Infinity,
      index = 0,
      updated = distances;
    const total = finite(sum(distances), "K-means inertia");
    for (let trial = 0; trial < trials; trial++) {
      let cut = rng.uniform() * total,
        i = 0;
      while (i < x.length - 1 && cut > distances[i]) cut -= distances[i++];
      const next = x.map((r, j) => Math.min(distances[j], distance2(r, x[i])));
      const cost = sum(next);
      if (cost < best) {
        best = cost;
        index = i;
        updated = next;
      }
    }
    distances = updated;
    centers.push([...x[index]]);
  }
  return centers;
}
function assign(x: Matrix, centers: Matrix) {
  const distances: number[] = [];
  const labels = x.map((row) => {
    let min = Infinity,
      label = 0;
    for (let i = 0; i < centers.length; i++) {
      const d = distance2(row, centers[i]);
      if (d < min) {
        min = d;
        label = i;
      }
    }
    distances.push(min);
    return label;
  });
  return { distances, labels };
}
export interface KMeansOptions {
  nClusters?: number;
  randomState?: number;
  maxIter?: number;
  tol?: number;
  nInit?: number;
  init?: "k-means++" | "random" | Matrix;
}
export class KMeans extends Transform {
  clusterCenters_?: number[][];
  inertia_?: number;
  labels_?: number[];
  nIter_?: number;
  constructor(readonly options: KMeansOptions = {}) {
    super();
  }
  clone() {
    return new KMeans({ ...this.options });
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    super.getFeatureNamesOut(names);
    return fitted(this.clusterCenters_).map((_, j) => "kmeans" + j);
  }
  fit(x: Matrix) {
    const p = matrix(x),
      {
        nClusters: k = 8,
        randomState,
        maxIter = 300,
        tol = 1e-4,
        init = "k-means++",
        nInit = init === "random" ? 10 : 1,
      } = this.options;
    check(
      integer(k, "nClusters") <= x.length,
      "nClusters exceeds sample count",
    );
    integer(nInit, "nInit");
    integer(maxIter, "maxIter");
    check(finite(tol, "tol") >= 0, "tol must be nonnegative");
    if (typeof init !== "string") {
      matrix(init, p);
      check(init.length === k, "Expected one center per cluster");
    } else
      check(
        init === "random" || init === "k-means++",
        "Invalid initialization",
      );
    const rng = new Random(randomState);
    const tolerance =
      tol *
      mean(
        columns(x).map((col) => {
          const m = mean(col);
          return mean(col.map((v) => (v - m) ** 2));
        }),
      );
    let best = Infinity,
      bestCenters: number[][] = [],
      bestLabels: number[] = [],
      iterations = 0;
    for (let run = 0; run < nInit; run++) {
      let centers =
        init === "k-means++"
          ? initialize(x, k, rng)
          : init === "random"
            ? rng
                .shuffle(range(x.length))
                .slice(0, k)
                .map((i) => [...x[i]])
            : init.map((r) => [...r]);
      let iter = 0,
        previous: number[] = [];
      while (iter < maxIter) {
        iter++;
        const { labels, distances } = assign(x, centers);
        const counts = zeros(k),
          next = range(k).map(() => zeros(p));
        labels.forEach((c, i) => {
          counts[c]++;
          for (let j = 0; j < p; j++) next[c][j] += x[i][j];
        });
        if (counts.includes(0)) {
          const order = range(x.length).sort(
            (a, b) => distances[b] - distances[a],
          );
          let cursor = 0;
          for (let c = 0; c < k; c++)
            if (!counts[c]) {
              while (
                cursor < order.length &&
                counts[labels[order[cursor]]] === 1
              )
                cursor++;
              const i = order[cursor++],
                from = labels[i];
              if (!distances[i]) break;
              counts[from]--;
              counts[c]++;
              for (let j = 0; j < p; j++) {
                next[from][j] -= x[i][j];
                next[c][j] = x[i][j];
              }
            }
        }
        const largest = argmax(counts);
        const means = next.map((_, c) => {
          const i = counts[c] ? c : largest;
          return next[i].map((v) => v / counts[i]);
        });
        const shift = sum(means.map((row, i) => distance2(row, centers[i])));
        centers = means;
        if (shift <= tolerance || labels.every((v, i) => v === previous[i]))
          break;
        previous = labels;
      }
      const { labels, distances } = assign(x, centers),
        cost = finite(sum(distances), "K-means inertia");
      if (cost < best) {
        best = cost;
        bestCenters = centers;
        bestLabels = labels;
        iterations = iter;
      }
    }
    this.nFeaturesIn_ = p;
    this.clusterCenters_ = bestCenters;
    this.labels_ = bestLabels;
    this.inertia_ = best;
    this.nIter_ = iterations;
    return this;
  }
  fitPredict(x: Matrix) {
    return [...this.fit(x).labels_!];
  }
  predict(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return assign(x, this.clusterCenters_!).labels;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) => this.clusterCenters_!.map((c) => euclidean(row, c)));
  }
  score(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return -sum(assign(x, this.clusterCenters_!).distances);
  }
}

// A neighbor must be within eps on every axis. Search the widest axis first,
// keeping a direct scan when its entire span fits in one window.
function radiusSearch(x: Matrix, eps: number) {
  let axis = -1,
    span = 2 * eps;
  for (let j = 0; j < x[0].length; j++) {
    let min = Infinity,
      max = -Infinity;
    for (const row of x) {
      min = Math.min(min, row[j]);
      max = Math.max(max, row[j]);
    }
    if (max - min > span) {
      axis = j;
      span = max - min;
    }
  }
  if (axis < 0)
    return (row: readonly number[]) => {
      const near: number[] = [];
      for (let j = 0; j < x.length; j++)
        if (euclidean(row, x[j]) <= eps) near.push(j);
      return near;
    };
  const order = range(x.length).sort((a, b) => x[a][axis] - x[b][axis]);
  return (row: readonly number[]) => {
    const near: number[] = [];
    const center = row[axis];
    let lo = 0,
      hi = order.length;
    // Compare differences directly to match the distance calculation at the boundary.
    while (lo < hi) {
      const mid = lo + Math.floor((hi - lo) / 2);
      if (center - x[order[mid]][axis] > eps) lo = mid + 1;
      else hi = mid;
    }
    for (let k = lo; k < order.length; k++) {
      const j = order[k];
      if (x[j][axis] - center > eps) break;
      if (euclidean(row, x[j]) <= eps) near.push(j);
    }
    return near;
  };
}

export class DBSCAN {
  labels_?: number[];
  coreSampleIndices_?: number[];
  components_?: number[][];
  nFeaturesIn_?: number;
  constructor(readonly options: { eps?: number; minSamples?: number } = {}) {}
  clone() {
    return new DBSCAN({ ...this.options });
  }
  fit(x: Matrix) {
    const p = matrix(x),
      { eps = 0.5, minSamples = 5 } = this.options;
    check(finite(eps, "eps") > 0, "eps must be positive");
    integer(minSamples, "minSamples");
    const search = radiusSearch(x, eps),
      visited = new Set<number>(),
      core: number[] = [],
      labels = zeros(x.length).fill(-1);
    let id = 0;
    const neighbors = (i: number) => {
      visited.add(i);
      const near = search(x[i]);
      if (near.length < minSamples) return [];
      core.push(i);
      return near;
    };
    for (let i = 0; i < x.length; i++)
      if (!visited.has(i)) {
        const queue = new Set(neighbors(i));
        if (!queue.size) continue;
        for (const j of queue) {
          if (labels[j] === -1) labels[j] = id;
          if (!visited.has(j))
            for (const t of neighbors(j)) if (labels[t] === -1) queue.add(t);
        }
        id++;
      }
    this.coreSampleIndices_ = core.sort((a, b) => a - b);
    this.components_ = core.map((i) => [...x[i]]);
    this.nFeaturesIn_ = p;
    this.labels_ = labels;
    return this;
  }
  fitPredict(x: Matrix) {
    return [...this.fit(x).labels_!];
  }
}

export function silhouetteScore(x: Matrix, y: readonly Label[]) {
  matrix(x);
  const { classes, codes } = encode(y, x.length);
  check(
    classes.length > 1 && classes.length < x.length,
    "Silhouette score requires 2 to n-1 clusters",
  );
  const counts = zeros(classes.length);
  for (const c of codes) counts[c]++;
  return mean(
    x.map((row, i) => {
      const c = codes[i];
      if (counts[c] === 1) return 0;
      const distances = zeros(counts.length);
      for (let j = 0; j < x.length; j++)
        distances[codes[j]] += euclidean(row, x[j]);
      const a = distances[c] / (counts[c] - 1);
      let b = Infinity;
      for (let j = 0; j < counts.length; j++)
        if (j !== c) b = Math.min(b, distances[j] / counts[j]);
      return (b - a) / (Math.max(a, b) || 1);
    }),
  );
}
