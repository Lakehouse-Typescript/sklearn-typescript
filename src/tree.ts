import { Classifier, Regressor } from "./base.js";
import {
  check,
  encode,
  fitted,
  integer,
  matrix,
  mean,
  numeric,
  Random,
  range,
  sum,
  zeros,
  type Label,
  type Matrix,
} from "./core.js";
export interface TreeOptions {
  maxDepth?: number;
  minSamplesLeaf?: number;
  minSamplesSplit?: number;
  maxFeatures?: number | "sqrt" | "log2";
  randomState?: number;
}
export interface ForestOptions extends TreeOptions {
  nEstimators?: number;
  bootstrap?: boolean;
}
export type TreeNode =
  | { value: number[] }
  | { feature: number; threshold: number; left: TreeNode; right: TreeNode };

function targetOrigin(y: number[], ids: number[]) {
  let low = y[ids[0]],
    high = low;
  for (const i of ids) {
    low = Math.min(low, y[i]);
    high = Math.max(high, y[i]);
  }
  // Squaring a common offset can consume over half the significand when
  // the spread is below 2^-13 of it. Otherwise retain the reference order
  // of arithmetic, which decides ties between equally good splits.
  return high - low < Math.abs(low) * 2 ** -13 ? low : 0;
}

function build(
  x: Matrix,
  y: number[],
  indices: number[],
  classes: number,
  o: TreeOptions,
  rng: Random,
  weights: number[],
  unit: number,
) {
  const p = x[0].length,
    importance = zeros(p);
  const minLeaf = integer(o.minSamplesLeaf ?? 1, "minSamplesLeaf"),
    minSplit = integer(o.minSamplesSplit ?? 2, "minSamplesSplit", 2);
  const depthLimit =
    o.maxDepth === undefined ? Infinity : integer(o.maxDepth, "maxDepth");
  const count =
    o.maxFeatures === "sqrt"
      ? Math.floor(Math.sqrt(p))
      : o.maxFeatures === "log2"
        ? Math.max(1, Math.floor(Math.log2(p)))
        : integer(o.maxFeatures ?? p, "maxFeatures");
  check(count <= p, "maxFeatures exceeds input width");
  // A single feature permutation is updated in depth-first node order.
  const features = range(p);
  // Xorshift requires a nonzero starting state.
  let state = Math.max(1, rng.index(0x7fffffff));
  function draw(n: number) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state & 0x7fffffff) % n;
  }
  function grow(ids: number[], depth: number, known: number[]): TreeNode {
    const n = ids.length,
      counts = zeros(classes),
      origin = classes ? 0 : targetOrigin(y, ids),
      mass = sum(ids.map((i) => weights[i]));
    let center = 0,
      impurity = 0,
      total = 0;
    if (classes) {
      for (const i of ids) counts[y[i]] += weights[i];
      impurity = mass - sum(counts.map((c) => c * c)) / mass;
    } else {
      total = sum(ids.map((i) => weights[i] * (y[i] - origin)));
      center = total / mass;
      for (const i of ids)
        impurity += weights[i] * (y[i] - origin - center) ** 2;
    }
    const leaf = () => ({
      value: classes ? counts.map((c) => c / mass) : [(origin + center) * unit],
    });
    if (
      depth >= depthLimit ||
      n < Math.max(minSplit, 2 * minLeaf) ||
      impurity <= 0
    )
      return leaf();
    let gain = -Infinity,
      feature = -1,
      threshold = 0,
      best = -Infinity;
    const constants = [...known];
    let remaining = p,
      drawn = 0,
      visited = 0;
    while (
      remaining > constants.length &&
      (visited < count || visited <= drawn + constants.length - known.length)
    ) {
      visited++;
      const found = constants.length - known.length;
      let slot = drawn + draw(remaining - found - drawn);
      if (slot < known.length) {
        [features[slot], features[drawn]] = [features[drawn], features[slot]];
        drawn++;
        continue;
      }
      slot += found;
      const j = features[slot];
      ids.sort((a, b) => x[a][j] - x[b][j]);
      if (x[ids[n - 1]][j] <= x[ids[0]][j] + 1e-7) {
        features[slot] = features[constants.length];
        features[constants.length] = j;
        constants.push(j);
        continue;
      }
      features[slot] = features[--remaining];
      features[remaining] = j;
      const left = zeros(classes),
        right = [...counts];
      let l2 = 0,
        r2 = sum(counts.map((c) => c * c)),
        partial = 0,
        lMass = 0,
        prev = 0;
      for (let l = minLeaf; l <= n - minLeaf; l++) {
        const lo = x[ids[l - 1]][j],
          hi = x[ids[l]][j];
        if (hi <= lo + 1e-7) continue;
        if (!classes && l - prev > n - l) {
          partial = total;
          lMass = mass;
          for (let t = n - 1; t >= l; t--) {
            partial -= weights[ids[t]] * (y[ids[t]] - origin);
            lMass -= weights[ids[t]];
          }
        } else
          for (let t = prev; t < l; t++) {
            const i = ids[t],
              target = y[i],
              w = weights[i];
            lMass += w;
            if (classes) {
              l2 += 2 * left[target] * w + w * w;
              left[target] += w;
              r2 -= 2 * right[target] * w - w * w;
              right[target] -= w;
            } else partial += (target - origin) * w;
          }
        prev = l;
        const rMass = mass - lMass;
        const proxy = classes
          ? -lMass * (1 - l2 / (lMass * lMass)) -
            rMass * (1 - r2 / (rMass * rMass))
          : (partial * partial) / lMass + (total - partial) ** 2 / rMass;
        if (proxy > best) {
          best = proxy;
          gain = classes
            ? impurity + proxy
            : (partial - lMass * center) ** 2 * (1 / lMass + 1 / rMass);
          feature = j;
          // Both endpoints are float32, so their midpoint fits in float64.
          threshold = (lo + hi) / 2;
        }
      }
    }
    constants.forEach((v, i) => (features[i] = v));
    if (feature === -1) return leaf();
    importance[feature] += Math.max(0, gain);
    let cut = 0,
      end = n;
    while (cut < end) {
      if (x[ids[cut]][feature] <= threshold) cut++;
      else {
        end--;
        [ids[cut], ids[end]] = [ids[end], ids[cut]];
      }
    }
    return {
      feature,
      threshold,
      left: grow(ids.slice(0, cut), depth + 1, constants),
      right: grow(ids.slice(cut), depth + 1, constants),
    };
  }
  const tree = grow(indices, 0, []);
  const total = sum(importance) || 1;
  return { tree, importance: importance.map((v) => v / total) };
}
function train(
  x: Matrix,
  y: number[],
  classes: number,
  o: ForestOptions,
  forest: boolean,
) {
  const rng = new Random(o.randomState),
    p = x[0].length,
    n = x.length;
  const data = x.map((row) =>
    row.map((v) => {
      const t = Math.fround(v);
      check(Number.isFinite(t), "Feature outside float32 range");
      return t;
    }),
  );
  const options: TreeOptions =
    forest && classes ? { ...o, maxFeatures: o.maxFeatures ?? "sqrt" } : o;
  // Use one power-of-two unit for the whole forest so squared gains stay
  // comparable across nodes, even when the original units overflow or underflow.
  let unit = 1;
  if (!classes) {
    const peak = y.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    if (peak && (peak > 2 ** 450 || peak < 2 ** -450)) {
      unit = 2 ** Math.min(1023, Math.floor(Math.log2(peak)));
      for (let i = 0; i < n; i++) y[i] /= unit;
    }
  }
  const trees: TreeNode[] = [],
    weights = zeros(p);
  const size = forest ? integer(o.nEstimators ?? 100, "nEstimators") : 1;
  for (let i = 0; i < size; i++) {
    const seed = forest ? rng.index(0x7fffffff) : undefined;
    const counts = zeros(n);
    if (forest && o.bootstrap !== false) {
      const sampling = new Random(seed);
      for (let j = 0; j < n; j++) counts[sampling.index(n)]++;
    } else counts.fill(1);
    const ids = range(n).filter((i) => counts[i] > 0);
    const { tree, importance } = build(
      data,
      y,
      ids,
      classes,
      options,
      forest ? new Random(seed) : rng,
      counts,
      unit,
    );
    trees.push(tree);
    for (let j = 0; j < p; j++) weights[j] += importance[j];
  }
  const total = sum(weights) || 1;
  return { trees, weights: weights.map((v) => v / total) };
}
function leafValue(row: readonly number[], node: TreeNode) {
  while ("feature" in node)
    node =
      Math.fround(row[node.feature]) <= node.threshold ? node.left : node.right;
  return node.value;
}
function infer(x: Matrix, trees: TreeNode[], k: number) {
  return x.map((row) => {
    const out = zeros(k);
    for (const tree of trees) {
      const values = leafValue(row, tree);
      for (let i = 0; i < k; i++) out[i] += values[i];
    }
    return out.map((v) => v / trees.length);
  });
}
abstract class TreeClassifier<T extends Label> extends Classifier<T> {
  trees_?: TreeNode[];
  featureImportances_?: number[];
  protected train(
    x: Matrix,
    y: readonly T[],
    options: ForestOptions,
    forest: boolean,
  ) {
    const p = matrix(x),
      { classes, codes } = encode(y, x.length);
    const { trees, weights } = train(x, codes, classes.length, options, forest);
    this.classes_ = classes;
    this.nFeaturesIn_ = p;
    this.trees_ = trees;
    this.featureImportances_ = weights;
    return this;
  }
  predictProba(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return infer(x, this.trees_!, this.classes_!.length);
  }
}
abstract class TreeRegressor extends Regressor {
  trees_?: TreeNode[];
  featureImportances_?: number[];
  protected train(
    x: Matrix,
    y: readonly number[],
    options: ForestOptions,
    forest: boolean,
  ) {
    const p = matrix(x);
    numeric(y, x.length);
    const { trees, weights } = train(x, [...y], 0, options, forest);
    this.nFeaturesIn_ = p;
    this.trees_ = trees;
    this.featureImportances_ = weights;
    return this;
  }
  predict(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    const trees = this.trees_!;
    const values = new Array<number>(trees.length);
    return x.map((row) => {
      for (let i = 0; i < trees.length; i++)
        values[i] = leafValue(row, trees[i])[0];
      return mean(values);
    });
  }
}
export class DecisionTreeClassifier<
  T extends Label = Label,
> extends TreeClassifier<T> {
  constructor(readonly options: TreeOptions = {}) {
    super();
  }
  clone() {
    return new DecisionTreeClassifier<T>({ ...this.options });
  }
  fit(x: Matrix, y: readonly T[]) {
    return this.train(x, y, this.options, false);
  }
}
export class DecisionTreeRegressor extends TreeRegressor {
  constructor(readonly options: TreeOptions = {}) {
    super();
  }
  clone() {
    return new DecisionTreeRegressor({ ...this.options });
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.train(x, y, this.options, false);
  }
}
export class RandomForestClassifier<
  T extends Label = Label,
> extends TreeClassifier<T> {
  constructor(readonly options: ForestOptions = {}) {
    super();
  }
  clone() {
    return new RandomForestClassifier<T>({ ...this.options });
  }
  fit(x: Matrix, y: readonly T[]) {
    return this.train(x, y, this.options, true);
  }
}
export class RandomForestRegressor extends TreeRegressor {
  constructor(readonly options: ForestOptions = {}) {
    super();
  }
  clone() {
    return new RandomForestRegressor({ ...this.options });
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.train(x, y, this.options, true);
  }
}
