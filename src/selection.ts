import {
  aligned,
  check,
  encode,
  finite,
  integer,
  mean,
  Random,
  range,
  sum,
  take,
  unique,
  zeros,
  type Label,
  type Predictor,
  type Table,
  type Matrix,
} from "./core.js";

export interface Split {
  train: number[];
  test: number[];
}
export interface SplitOptions {
  testSize?: number;
  randomState?: number;
  shuffle?: boolean;
  stratify?: boolean | readonly Label[];
}

function stratified(y: readonly Label[], nTrain: number, rng: Random): Split {
  const { classes, codes } = encode(y, y.length);
  const groups = classes.map((): number[] => []);
  codes.forEach((c, i) => groups[c].push(i));
  check(
    groups.every((g) => g.length >= 2),
    "Stratification requires at least two samples in each class",
  );
  check(
    Math.min(nTrain, y.length - nTrain) >= classes.length,
    "Both partitions need room for each class",
  );
  const quotas = groups.map((g) => (g.length / y.length) * nTrain);
  const sizes = quotas.map(Math.floor),
    remainders = quotas.map((v, i) => v - sizes[i]);
  let left = nTrain - sum(sizes);
  for (const value of [...new Set(remainders)].sort((a, b) => b - a)) {
    if (!left) break;
    const tied = range(classes.length).filter((i) => remainders[i] === value);
    const winners = rng.shuffle(tied).slice(0, left);
    for (const i of winners) sizes[i]++;
    left -= winners.length;
  }
  const train: number[] = [],
    test: number[] = [];
  groups.forEach((group, i) => {
    rng
      .shuffle(group)
      .forEach((idx, j) => (j < sizes[i] ? train : test).push(idx));
  });
  return { train: rng.shuffle(train), test: rng.shuffle(test) };
}

export function trainTestSplit<R, T extends Label>(
  x: readonly R[],
  y: readonly T[],
  options: SplitOptions = {},
) {
  aligned(y, x.length);
  const {
    testSize = 0.25,
    shuffle = true,
    stratify = false,
    randomState,
  } = options;
  const n = x.length,
    k = testSize < 1 ? Math.ceil(n * testSize) : integer(testSize, "testSize");
  check(k > 0 && k < n, "testSize must leave both partitions nonempty");
  const rng = new Random(randomState),
    ids = range(n);
  let split: Split;
  if (stratify) {
    check(shuffle, "Stratification requires shuffling");
    const labels = stratify === true ? y : stratify;
    aligned(labels, n);
    split = stratified(labels, n - k, rng);
  } else if (shuffle) {
    rng.shuffle(ids);
    split = { train: ids.slice(k), test: ids.slice(0, k) };
  } else split = { train: ids.slice(0, n - k), test: ids.slice(n - k) };
  const { train, test } = split;
  return {
    xTrain: take(x, train),
    xTest: take(x, test),
    yTrain: take(y, train),
    yTest: take(y, test),
    trainIndices: train,
    testIndices: test,
  };
}

export interface Splitter {
  split(x: readonly unknown[], y?: readonly Label[]): Split[];
}
export interface FoldOptions {
  nSplits?: number;
  shuffle?: boolean;
  randomState?: number;
}
function foldSetup(n: number, options: FoldOptions) {
  const k = integer(options.nSplits ?? 5, "nSplits", 2);
  check(k <= n, "nSplits exceeds sample count");
  check(
    options.shuffle || options.randomState === undefined,
    "Enable shuffle to use randomState",
  );
  return { k, rng: new Random(options.randomState), ids: range(n) };
}
function partition(ids: number[], assignment: number[], k: number) {
  return range(k).map((f) => ({
    train: ids.filter((i) => assignment[i] !== f),
    test: ids.filter((i) => assignment[i] === f),
  }));
}
export class KFold implements Splitter {
  constructor(readonly options: FoldOptions = {}) {}
  split(x: readonly unknown[], y?: readonly Label[]) {
    if (y) aligned(y, x.length);
    const { k, rng, ids } = foldSetup(x.length, this.options);
    const order = this.options.shuffle ? rng.shuffle([...ids]) : ids;
    const assignment = zeros(ids.length);
    let offset = 0;
    for (let f = 0; f < k; f++) {
      const size = Math.floor(x.length / k) + Number(f < x.length % k);
      for (let j = 0; j < size; j++) assignment[order[offset++]] = f;
    }
    return partition(ids, assignment, k);
  }
}
export class StratifiedKFold implements Splitter {
  constructor(readonly options: FoldOptions = {}) {}
  split(x: readonly unknown[], y?: readonly Label[]) {
    check(y, "StratifiedKFold requires labels");
    unique(y, x.length);
    const { k, rng, ids } = foldSetup(x.length, this.options);
    const groups = new Map<Label, number[]>();
    y.forEach((v, i) => {
      if (!groups.has(v)) groups.set(v, []);
      groups.get(v)!.push(i);
    });
    check(
      [...groups.values()].some((g) => g.length >= k),
      "nSplits exceeds the size of every class",
    );
    const assignment = zeros(ids.length);
    let offset = 0;
    for (const group of groups.values()) {
      const folds = group.map((_, i) => (offset + i) % k).sort((a, b) => a - b);
      if (this.options.shuffle) rng.shuffle(folds);
      group.forEach((id, j) => (assignment[id] = folds[j]));
      offset += group.length;
    }
    return partition(ids, assignment, k);
  }
}

export class TimeSeriesSplit implements Splitter {
  constructor(
    readonly options: {
      nSplits?: number;
      testSize?: number;
      gap?: number;
      maxTrainSize?: number;
    } = {},
  ) {}
  split(x: readonly unknown[], y?: readonly Label[]) {
    const n = x.length;
    if (y) aligned(y, n);
    const k = integer(this.options.nSplits ?? 5, "nSplits", 2);
    const size = integer(
      this.options.testSize ?? Math.floor(n / (k + 1)),
      "testSize",
    );
    const gap = integer(this.options.gap ?? 0, "gap", 0),
      limit = integer(this.options.maxTrainSize ?? n, "maxTrainSize");
    check(n > k * size + gap, "Too few samples for requested folds and gap");
    const ids = range(n);
    return range(k).map((i) => {
      const start = n - (k - i) * size,
        end = start - gap;
      return {
        train: ids.slice(Math.max(0, end - limit), end),
        test: ids.slice(start, start + size),
      };
    });
  }
}

export interface CVOptions<T extends Label> {
  cv?: number | Splitter;
  scoring?: (truth: readonly T[], predictions: readonly T[]) => number;
}
function splits<T extends Label, X extends Table>(
  model: Predictor<T, X>,
  x: X,
  y: readonly T[],
  cv: number | Splitter = 5,
) {
  aligned(y, x.length);
  const splitter =
    typeof cv === "number"
      ? model.task === "classification"
        ? new StratifiedKFold({ nSplits: cv })
        : new KFold({ nSplits: cv })
      : cv;
  const folds = splitter.split(x, y);
  check(folds.length, "Expected at least one validation fold");
  for (const { train, test } of folds) {
    const all = [...train, ...test];
    check(
      train.length &&
        test.length &&
        all.every((i) => Number.isInteger(i) && i >= 0 && i < x.length) &&
        new Set(all).size === all.length,
      "Invalid, overlapping or empty fold",
    );
  }
  return folds;
}
function evaluate<T extends Label, X extends Table>(
  model: Predictor<T, X>,
  x: X,
  y: readonly T[],
  folds: Split[],
  scoring?: CVOptions<T>["scoring"],
) {
  return folds.map(({ train, test }) => {
    const copy = model
      .clone()
      .fit(take(x, train) as unknown as X, take(y, train));
    const features = take(x, test) as unknown as X,
      truth = take(y, test);
    return scoring
      ? scoring(truth, copy.predict(features))
      : copy.score(features, truth);
  });
}
export function crossValScore<T extends Label, X extends Table>(
  model: Predictor<T, X>,
  x: X,
  y: readonly T[],
  options: CVOptions<T> = {},
) {
  return evaluate(
    model,
    x,
    y,
    splits(model, x, y, options.cv),
    options.scoring,
  );
}
export function crossValPredict<T extends Label, X extends Table>(
  model: Predictor<T, X>,
  x: X,
  y: readonly T[],
  options: { cv?: number | Splitter } = {},
) {
  const folds = splits(model, x, y, options.cv);
  const ids = folds.flatMap((f) => f.test);
  check(
    ids.length === x.length && new Set(ids).size === x.length,
    "Each sample must appear in exactly one test fold",
  );
  const out: T[] = Array(x.length);
  for (const { train, test } of folds) {
    const copy = model
      .clone()
      .fit(take(x, train) as unknown as X, take(y, train));
    const pred = copy.predict(take(x, test) as unknown as X);
    aligned(pred, test.length);
    test.forEach((id, i) => (out[id] = pred[i]));
  }
  return out;
}

export function parameterGrid<P extends object>(grid: {
  [K in keyof P]: readonly P[K][];
}): P[] {
  let candidates = [{} as P];
  for (const key of Object.keys(grid) as (keyof P)[]) {
    const values = grid[key];
    check(
      Array.isArray(values) && values.length,
      "Each grid entry needs at least one value",
    );
    candidates = candidates.flatMap((params) =>
      values.map((v) => ({ ...params, [key]: v })),
    );
  }
  return candidates;
}
export class GridSearchCV<
  P extends object,
  T extends Label,
  X extends Table = Matrix,
> {
  bestParams_?: P;
  bestScore_?: number;
  bestEstimator_?: Predictor<T, X>;
  cvResults_?: {
    params: P;
    scores: number[];
    meanScore: number;
    stdScore: number;
  }[];
  constructor(
    readonly factory: (params: P) => Predictor<T, X>,
    readonly grid: { [K in keyof P]: readonly P[K][] },
    readonly options: CVOptions<T> = {},
  ) {}
  fit(x: X, y: readonly T[]) {
    const candidates = parameterGrid<P>(this.grid);
    const folds = splits(this.factory(candidates[0]), x, y, this.options.cv);
    const results = candidates.map((params) => {
      const scores = evaluate(
        this.factory(params),
        x,
        y,
        folds,
        this.options.scoring,
      );
      const avg = finite(mean(scores), "Mean validation score");
      return {
        params,
        scores,
        meanScore: avg,
        stdScore: Math.sqrt(mean(scores.map((v) => (v - avg) ** 2))),
      };
    });
    const best = results.reduce((a, b) => (b.meanScore > a.meanScore ? b : a));
    const estimator = this.factory(best.params).clone().fit(x, y);
    this.cvResults_ = results;
    this.bestParams_ = best.params;
    this.bestScore_ = best.meanScore;
    this.bestEstimator_ = estimator;
    return this;
  }
  predict(x: X) {
    check(this.bestEstimator_, "Fit the search first");
    return this.bestEstimator_.predict(x);
  }
}
