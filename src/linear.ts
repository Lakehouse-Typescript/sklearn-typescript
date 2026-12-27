import { Classifier, Regressor } from "./base.js";
import {
  check,
  columns,
  dot,
  encode,
  finite,
  fitted,
  integer,
  matrix,
  mean,
  numeric,
  range,
  softmax,
  zeros,
  type Label,
  type Matrix,
} from "./core.js";
import { svd } from "./linalg.js";

abstract class LeastSquares extends Regressor {
  coef_?: number[];
  intercept_?: number;
  rank_?: number;
  singular_?: number[];
  protected solve(
    x: Matrix,
    y: readonly number[],
    alpha: number,
    intercept = true,
  ) {
    const p = matrix(x);
    numeric(y, x.length);
    check(finite(alpha, "alpha") >= 0, "alpha must be nonnegative");
    const m = intercept ? columns(x).map(mean) : zeros(p),
      b = intercept ? mean(y) : 0;
    const target = y.map((v) => v - b);
    const { right, left, singular, tol } = svd(
      x.map((row) => row.map((v, j) => v - m[j])),
    );
    const coef = zeros(p);
    singular.forEach((s, i) => {
      if (s <= tol) return;
      const factor = dot(left[i], target) / (s + alpha / s);
      for (let j = 0; j < p; j++) coef[j] += factor * right[i][j];
    });
    this.intercept_ = finite(b - dot(m, coef), "intercept");
    this.nFeaturesIn_ = p;
    this.coef_ = coef;
    this.rank_ = singular.filter((s) => s > tol).length;
    this.singular_ = singular;
    return this;
  }
  predict(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) => dot(row, this.coef_!) + this.intercept_!);
  }
}
export class LinearRegression extends LeastSquares {
  constructor(readonly options: { fitIntercept?: boolean } = {}) {
    super();
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.solve(x, y, 0, this.options.fitIntercept);
  }
  clone() {
    return new LinearRegression({ ...this.options });
  }
}
export class Ridge extends LeastSquares {
  constructor(
    readonly options: { fitIntercept?: boolean; alpha?: number } = {},
  ) {
    super();
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.solve(x, y, this.options.alpha ?? 1, this.options.fitIntercept);
  }
  clone() {
    return new Ridge({ ...this.options });
  }
}

type Objective = (w: number[]) => { loss: number; gradient: number[] };
function minimize(
  objective: Objective,
  size: number,
  maxIter: number,
  tol: number,
) {
  let w = zeros(size),
    { loss, gradient } = objective(w);
  const history: { s: number[]; y: number[]; rho: number }[] = [];
  let iter = 0;
  while (iter < maxIter && gradient.some((v) => Math.abs(v) > tol)) {
    // L-BFGS two-loop recursion, followed by Armijo backtracking.
    const direction = [...gradient],
      weights = zeros(history.length);
    for (let i = history.length - 1; i >= 0; i--) {
      const { s, y, rho } = history[i];
      weights[i] = rho * dot(s, direction);
      for (let j = 0; j < size; j++) direction[j] -= weights[i] * y[j];
    }
    const last = history.at(-1);
    const scale = last ? dot(last.s, last.y) / dot(last.y, last.y) : 1;
    for (let j = 0; j < size; j++) direction[j] *= scale;
    history.forEach(({ s, y, rho }, i) => {
      const beta = rho * dot(y, direction);
      for (let j = 0; j < size; j++) direction[j] += s[j] * (weights[i] - beta);
    });
    const slope = dot(gradient, direction);
    let step = 1;
    for (; ; step /= 2) {
      const candidate = w.map((v, i) => v - step * direction[i]);
      if (candidate.every((v, i) => v === w[i]))
        return { w, iter, converged: false };
      const next = objective(candidate);
      // At machine precision, a smaller gradient can resolve a rounded loss tie.
      const tie =
        Math.abs(next.loss - loss) <= Number.EPSILON * 8 * Math.max(1, loss);
      if (
        Number.isFinite(next.loss) &&
        ((next.loss < loss && next.loss <= loss - 1e-4 * step * slope) ||
          (tie && dot(next.gradient, next.gradient) < dot(gradient, gradient)))
      ) {
        const s = candidate.map((v, i) => v - w[i]),
          y = next.gradient.map((v, i) => v - gradient[i]);
        const sy = dot(s, y);
        if (sy > 1e-18) {
          history.push({ s, y, rho: 1 / sy });
          if (history.length > 10) history.shift();
        }
        w = candidate;
        gradient = next.gradient;
        loss = next.loss;
        break;
      }
      check(step > 1e-24, "Line search failed. Scale features before training");
    }
    iter++;
  }
  return { w, iter, converged: gradient.every((v) => Math.abs(v) <= tol) };
}

export interface LogisticOptions {
  alpha?: number;
  C?: number;
  fitIntercept?: boolean;
  maxIter?: number;
  tol?: number;
  classWeight?: "balanced";
}
export class LogisticRegression<T extends Label = Label> extends Classifier<T> {
  coef_?: number[][];
  intercept_?: number[];
  nIter_?: number;
  converged_?: boolean;
  constructor(readonly options: LogisticOptions = {}) {
    super();
  }
  clone() {
    return new LogisticRegression<T>({ ...this.options });
  }
  fit(x: Matrix, y: readonly T[]) {
    const p = matrix(x),
      n = x.length,
      { classes, codes } = encode(y, n),
      k = classes.length;
    check(k >= 2, "Logistic regression requires at least two classes");
    const {
      C = 1,
      fitIntercept = true,
      maxIter = 100,
      tol = 1e-8,
      classWeight,
    } = this.options;
    integer(maxIter, "maxIter");
    check(
      this.options.alpha === undefined || this.options.C === undefined,
      "Choose alpha or C",
    );
    check(
      finite(C, "C") > 0 && finite(tol, "tol") > 0,
      "C and tol must be positive",
    );
    const alpha = finite(this.options.alpha ?? 1 / C, "alpha");
    check(alpha >= 0, "alpha must be nonnegative");
    const counts = zeros(k);
    for (const i of codes) counts[i]++;
    const h = k === 2 ? 1 : k,
      d = p + Number(fitIntercept);
    const objective: Objective = (w) => {
      let loss = 0;
      const gradient = zeros(w.length);
      for (let i = 0; i < n; i++) {
        const row = x[i],
          label = codes[i];
        const weight = classWeight === "balanced" ? n / (k * counts[label]) : 1;
        const scores = zeros(k);
        let max = -Infinity;
        for (let c = 0; c < k; c++) {
          const offset = (c - (k === 2 ? 1 : 0)) * d;
          let z = 0;
          if (offset >= 0) {
            if (fitIntercept) z = w[offset + p];
            for (let j = 0; j < p; j++) z += row[j] * w[offset + j];
          }
          scores[c] = z;
          max = Math.max(max, z);
        }
        loss += (max - scores[label]) * weight;
        let total = 0;
        for (let c = 0; c < k; c++) {
          scores[c] = Math.exp(scores[c] - max);
          total += scores[c];
        }
        loss += Math.log(total) * weight;
        for (let a = 0; a < h; a++) {
          const c = k === 2 ? 1 : a;
          const error = (scores[c] / total - Number(c === label)) * weight;
          for (let j = 0; j < p; j++) gradient[a * d + j] += row[j] * error;
          if (fitIntercept) gradient[a * d + p] += error;
        }
      }
      for (let j = 0; j < w.length; j++) {
        if (j % d < p) {
          loss += (alpha * w[j] * w[j]) / 2;
          gradient[j] += alpha * w[j];
        }
        gradient[j] /= n;
      }
      return { loss: loss / n, gradient };
    };
    const { w, iter, converged } = minimize(objective, h * d, maxIter, tol);
    this.coef_ = range(h).map((a) => w.slice(a * d, a * d + p));
    this.intercept_ = range(h).map((a) => (fitIntercept ? w[a * d + p] : 0));
    this.nFeaturesIn_ = p;
    this.classes_ = classes;
    this.nIter_ = iter;
    this.converged_ = converged;
    return this;
  }
  decisionFunction(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) =>
      this.coef_!.map((coef, i) => dot(row, coef) + this.intercept_![i]),
    );
  }
  predictProba(x: Matrix) {
    return this.decisionFunction(x).map((z) =>
      softmax(z.length === 1 ? [0, z[0]] : z),
    );
  }
}

export interface LassoOptions {
  alpha?: number;
  fitIntercept?: boolean;
  positive?: boolean;
  maxIter?: number;
  tol?: number;
}
export interface ElasticNetOptions extends LassoOptions {
  l1Ratio?: number;
}
abstract class CoordinateRegression extends Regressor {
  coef_?: number[];
  intercept_?: number;
  nIter_?: number;
  converged_?: boolean;
  protected solve(x: Matrix, y: readonly number[], options: ElasticNetOptions) {
    const p = matrix(x),
      n = x.length;
    numeric(y, n);
    const {
      alpha = 1,
      l1Ratio = 0.5,
      maxIter = 1000,
      tol = 1e-8,
      fitIntercept = true,
      positive = false,
    } = options;
    check(
      finite(alpha, "alpha") > 0 && finite(tol, "tol") > 0,
      "alpha and tol must be positive",
    );
    check(l1Ratio >= 0 && l1Ratio <= 1, "l1Ratio must be between zero and one");
    integer(maxIter, "maxIter");
    const cols = columns(x),
      m = fitIntercept ? cols.map(mean) : zeros(p),
      b = fitIntercept ? mean(y) : 0;
    const residual = y.map((v) => v - b),
      coef = zeros(p);
    const threshold = n * alpha * l1Ratio,
      penalty = n * alpha * (1 - l1Ratio);
    const norms = cols.map((col, j) => {
      for (let i = 0; i < n; i++) col[i] -= m[j];
      return dot(col, col);
    });
    let iter = 0,
      converged = false;
    while (iter < maxIter) {
      iter++;
      let change = 0,
        scale = 0;
      for (let j = 0; j < p; j++) {
        if (!norms[j]) continue;
        const col = cols[j],
          old = coef[j];
        const rho = dot(col, residual) + old * norms[j];
        const next =
          positive && rho < 0
            ? 0
            : (Math.sign(rho) * Math.max(0, Math.abs(rho) - threshold)) /
              (norms[j] + penalty);
        if (next !== old) {
          for (let i = 0; i < n; i++) residual[i] += (old - next) * col[i];
          change = Math.max(change, Math.abs(next - old));
          coef[j] = next;
        }
        scale = Math.max(scale, Math.abs(next));
      }
      if (change <= tol * scale) {
        converged = true;
        break;
      }
    }
    this.intercept_ = finite(b - dot(m, coef), "intercept");
    this.coef_ = coef;
    this.nIter_ = iter;
    this.converged_ = converged;
    this.nFeaturesIn_ = p;
    return this;
  }
  predict(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) => dot(row, this.coef_!) + this.intercept_!);
  }
}
export class Lasso extends CoordinateRegression {
  constructor(readonly options: LassoOptions = {}) {
    super();
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.solve(x, y, { ...this.options, l1Ratio: 1 });
  }
  clone() {
    return new Lasso({ ...this.options });
  }
}
export class ElasticNet extends CoordinateRegression {
  constructor(readonly options: ElasticNetOptions = {}) {
    super();
  }
  fit(x: Matrix, y: readonly number[]) {
    return this.solve(x, y, this.options);
  }
  clone() {
    return new ElasticNet({ ...this.options });
  }
}
