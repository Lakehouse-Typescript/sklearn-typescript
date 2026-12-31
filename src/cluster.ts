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
  normScale,
  Random,
  range,
  zeros,
  type Matrix,
  type Label,
} from "./core.js";

// Compare lengths before squaring. A finite separation may have a square
// of zero or Infinity, even when the final within-cluster error is finite.
function distanceCost(distances: number[]) {
  let total = 0;
  for (const d of distances) {
    total += d * d;
  }
  if (total >= 2 ** -1022 && Number.isFinite(total)) {
    return { norm: Math.sqrt(total), inertia: total };
  }
  const scale = Number.isFinite(total) ? 1 / normScale : normScale;
  total = 0;
  for (const d of distances) {
    total += (d / scale) ** 2;
  }
  // Keep the norm for comparing runs even when inertia rounds to zero.
  return { norm: Math.sqrt(total) * scale, inertia: total * scale * scale };
}

function initialize(x: Matrix, k: number, rng: Random) {
  const centers = [[...x[Math.floor(rng.uniform() * x.length)]]];
  if (k === 1) {
    return centers;
  }
  let distances = x.map((r) => euclidean(r, centers[0]));
  const weights = new Array<number>(x.length);
  // Keep the winning distances separate while evaluating the next candidate.
  let winner = new Array<number>(x.length),
    trialDistances = new Array<number>(x.length);
  const trials = 2 + Math.floor(Math.log(k));
  while (centers.length < k) {
    let best = Infinity,
      index = 0;
    // Normalize before squaring so widely separated seeds are still usable.
    const scale = distances[argmax(distances)] || 1;
    let total = 0;
    for (let j = 0; j < x.length; j++) {
      const d = distances[j];
      weights[j] = d === scale ? 1 : (d / scale) ** 2;
      total += weights[j];
    }
    for (let trial = 0; trial < trials; trial++) {
      let cut = rng.uniform() * total,
        i = 0;
      while (i < x.length - 1 && cut > weights[i]) {
        cut -= weights[i++];
      }
      for (let j = 0; j < x.length; j++) {
        trialDistances[j] = Math.min(distances[j], euclidean(x[j], x[i]));
      }
      const cost = distanceCost(trialDistances).norm;
      if (trial === 0 || cost < best) {
        best = cost;
        index = i;
        [winner, trialDistances] = [trialDistances, winner];
      }
    }
    [distances, winner] = [winner, distances];
    centers.push([...x[index]]);
  }
  return centers;
}
function assign(
  x: Matrix,
  centers: Matrix,
  previous?: { labels: number[]; distances: number[] },
) {
  const distances = previous?.distances ?? new Array<number>(x.length);
  const labels = previous?.labels ?? new Array<number>(x.length);
  let unchanged = previous !== undefined;
  for (let j = 0; j < x.length; j++) {
    const row = x[j];
    let min = Infinity,
      label = 0;
    for (let i = 0; i < centers.length; i++) {
      const d = distance2(row, centers[i]);
      if (d < min) {
        min = d;
        label = i;
      }
    }
    // Only recheck the row if squaring may have lost the ordering.
    if (min < 2 ** -1022 || !Number.isFinite(min)) {
      min = Infinity;
      for (let i = 0; i < centers.length; i++) {
        const d = euclidean(row, centers[i]);
        if (d < min) {
          min = d;
          label = i;
        }
      }
    } else {
      min = Math.sqrt(min);
    }
    distances[j] = min;
    if (labels[j] !== label) {
      labels[j] = label;
      unchanged = false;
    }
  }
  return { distances, labels, unchanged };
}

function relocateEmpty(
  labels: number[],
  distances: number[],
  counts: number[],
) {
  // Keep the original assignments for the convergence check. Move rows before
  // summing so removing a distant point cannot cancel the entire donor sum.
  const members = labels.slice();
  const order = range(labels.length).sort(
    (a, b) => distances[b] - distances[a],
  );
  let cursor = 0;
  for (let c = 0; c < counts.length; c++) {
    if (counts[c]) {
      continue;
    }
    while (cursor < order.length && counts[labels[order[cursor]]] === 1) {
      cursor++;
    }
    const i = order[cursor++];
    if (!distances[i]) {
      break;
    }
    counts[labels[i]]--;
    counts[c]++;
    members[i] = c;
  }
  return members;
}

function updateCenters(
  x: Matrix,
  k: number,
  labels: number[],
  distances: number[],
) {
  const counts = zeros(k);
  const radii = zeros(k);
  for (let i = 0; i < labels.length; i++) {
    const c = labels[i];
    counts[c]++;
    radii[c] = Math.max(radii[c], distances[i]);
  }
  const members = counts.includes(0)
    ? relocateEmpty(labels, distances, counts)
    : labels;
  // Subtract the endpoint nearest zero in each cluster and feature. This
  // removes common offsets without introducing one for mixed-sign values.
  const origins = new Array<number[]>(k);
  const p = x[0].length;
  for (let i = 0; i < x.length; i++) {
    const c = members[i],
      row = x[i],
      origin = origins[c];
    if (!origin) {
      origins[c] = [...row];
      continue;
    }
    for (let j = 0; j < p; j++) {
      const v = origin[j];
      if (v > 0) {
        origin[j] = Math.max(0, Math.min(v, row[j]));
      } else if (v < 0) {
        origin[j] = Math.min(0, Math.max(v, row[j]));
      }
    }
  }
  const sums = range(k).map(() => zeros(p));
  for (let i = 0; i < x.length; i++) {
    const c = members[i],
      row = x[i],
      origin = origins[c],
      total = sums[c];
    for (let j = 0; j < p; j++) {
      total[j] += row[j] - origin[j];
    }
  }
  const largest = argmax(counts);
  let groups: number[][] | undefined;
  return counts.map((count, c) => {
    const i = count ? c : largest;
    return sums[i].map((v, j) => {
      const origin = origins[i][j];
      const value = origin + v / counts[i];
      // Mixed signs can cancel most of the sum. Only group the original
      // observations for a compensated mean when precision is at risk.
      if (
        !Number.isFinite(value) ||
        (origin === 0 && Math.abs(value) < Math.sqrt(Number.EPSILON) * radii[i])
      ) {
        if (!groups) {
          groups = range(k).map(() => []);
          members.forEach((id, n) => groups![id].push(n));
        }
        return mean(groups[i].map((n) => x[n][j]));
      }
      return value;
    });
  });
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
    } else {
      check(
        init === "random" || init === "k-means++",
        "Invalid initialization",
      );
    }
    const rng = new Random(randomState);
    const center = columns(x).map(mean);
    const tolerance =
      Math.sqrt(tol / (x.length * p)) *
      distanceCost(x.map((row) => euclidean(row, center))).norm;
    let best = Infinity,
      inertia = Infinity,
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
      let iter = 0;
      let assignment = assign(x, centers);
      while (iter < maxIter) {
        iter++;
        const { labels, distances, unchanged } = assignment;
        const means = updateCenters(x, k, labels, distances);
        // Reuse the last assignment only when the stored centers are identical.
        if (means.every((row, i) => row.every((v, j) => v === centers[i][j]))) {
          break;
        }
        const shift = distanceCost(
          means.map((row, i) => euclidean(row, centers[i])),
        ).norm;
        centers = means;
        assignment = assign(x, centers, assignment);
        if (shift <= tolerance || unchanged) {
          break;
        }
      }
      const cost = distanceCost(assignment.distances);
      if (cost.norm < best) {
        best = cost.norm;
        inertia = cost.inertia;
        bestCenters = centers;
        bestLabels = assignment.labels;
        iterations = iter;
      }
    }
    this.inertia_ = finite(inertia, "K-means inertia");
    this.nFeaturesIn_ = p;
    this.clusterCenters_ = bestCenters;
    this.labels_ = bestLabels;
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
    return -distanceCost(assign(x, this.clusterCenters_!).distances).inertia;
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
