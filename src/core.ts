export type Label = string | number | boolean;
export type Matrix = readonly (readonly number[])[];
export type Table = readonly (readonly (Label | null)[])[];
export type Task = "classification" | "regression";

export interface Predictor<T extends Label = Label, X extends Table = Matrix> {
  readonly task: Task;
  fit(x: X, y: readonly T[]): this;
  predict(x: X): T[];
  score(x: X, y: readonly T[]): number;
  clone(): Predictor<T, X>;
  predictProba?(x: X): number[][];
  readonly classes_?: readonly T[] | undefined;
}
export interface Transformer<X extends Table = Matrix> {
  fit(x: X): this;
  transform(x: X): number[][];
  fitTransform(x: X): number[][];
  clone(): Transformer<X>;
  getFeatureNamesOut?(names?: readonly string[]): string[];
}
export class NotFittedError extends Error {
  override name = "NotFittedError";
  constructor() {
    super("Call fit before using this estimator");
  }
}
export function check(condition: unknown, message: string): asserts condition {
  if (!condition) throw new RangeError(message);
}
export function fitted<T>(value: T | undefined): T {
  if (value === undefined) throw new NotFittedError();
  return value;
}
export function integer(n: number, key: string, min = 1) {
  check(
    Number.isSafeInteger(n) && n >= min,
    `${key} must be an integer >= ${min}`,
  );
  return n;
}
export function finite(n: number, key: string) {
  check(Number.isFinite(n), key + " must be finite");
  return n;
}
export function shape(x: Table, width?: number) {
  check(
    Array.isArray(x) && x.length > 0 && Array.isArray(x[0]) && x[0].length > 0,
    "Expected a nonempty 2D array",
  );
  const p = width ?? x[0].length;
  for (const row of x)
    if (!Array.isArray(row) || row.length !== p)
      throw new RangeError(`Expected ${p} features per row`);
  return p;
}
export function matrix(x: Matrix, width?: number) {
  const p = shape(x, width);
  for (const row of x)
    for (const v of row)
      check(Number.isFinite(v), "Features must be finite numbers");
  return p;
}
export function aligned(y: readonly unknown[], n: number) {
  check(
    Array.isArray(y) && n > 0 && y.length === n,
    `Expected ${n} aligned samples`,
  );
}
export function numeric(y: readonly number[], n: number) {
  aligned(y, n);
  for (const v of y) finite(v, "Target");
}
export function validateLabels(y: readonly Label[], first: Label) {
  for (const v of y)
    check(
      typeof v === typeof first &&
        (typeof v === "boolean" || typeof v === "string" || Number.isFinite(v)),
      "Use labels of one type: strings, booleans or finite numbers",
    );
}
export function unique<T extends Label>(y: readonly T[], n = y.length): T[] {
  aligned(y, n);
  validateLabels(y, y[0]);
  return [...new Set(y)].sort((a, b) => Number(a > b) - Number(a < b));
}
export function encode<T extends Label>(y: readonly T[], n: number) {
  const classes = unique(y, n);
  const indices = new Map(classes.map((label, i) => [label, i]));
  return { classes, codes: y.map((v) => indices.get(v)!) };
}
export function range(n: number) {
  return Array.from({ length: n }, (_, i) => i);
}
export function zeros(n: number): number[] {
  return Array(n).fill(0);
}
export function sum(x: readonly number[]) {
  return x.reduce((a, b) => a + b, 0);
}
export function mean(x: readonly number[]) {
  if (!x.length) return NaN;
  if (x.every((v) => v === x[0])) return x[0];
  return compensatedAverage(x, x.length);
}
export function compensatedAverage(x: readonly number[], divisor: number) {
  // Compensate the sum itself. Subtracting a large first observation from
  // every sample can erase a small remainder before summation even begins.
  function average(scale: number) {
    let total = 0,
      error = 0;
    for (const value of x) {
      const v = value / scale,
        next = total + v;
      if (Number.isFinite(next))
        error +=
          Math.abs(total) >= Math.abs(v) ? total - next + v : v - next + total;
      total = next;
    }
    return ((total + error) / divisor) * scale;
  }
  const result = average(1);
  return Number.isFinite(result)
    ? result
    : average(2 ** Math.ceil(Math.log2(x.length)));
}
export function columns(x: Matrix) {
  return x[0].map((_, j) => x.map((row) => row[j]));
}
export function argmax(x: readonly number[]) {
  let best = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
  return best;
}
export function dot(a: readonly number[], b: readonly number[]) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function distance2(a: readonly number[], b: readonly number[]) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s;
}
// A binary shift preserves significands. Even the smallest positive double
// becomes 2^-474 when shifted up, and the largest drops below 2^424 when
// shifted down, leaving room to square and sum the differences.
export const normScale = 2 ** 600;
// Scale before subtraction so even opposite endpoints have a finite difference.
export function scaledDistance(
  a: readonly number[],
  b: readonly number[],
  manhattan: boolean,
) {
  let total = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] / normScale - b[i] / normScale;
    total += manhattan ? Math.abs(d) : d * d;
  }
  return manhattan ? total : Math.sqrt(total);
}
export function euclidean(a: readonly number[], b: readonly number[]) {
  const squared = distance2(a, b);
  if (squared >= 2 ** -1022 && Number.isFinite(squared))
    return Math.sqrt(squared);
  if (!Number.isFinite(squared)) {
    return scaledDistance(a, b, false) * normScale;
  }
  let total = 0;
  for (let i = 0; i < a.length; i++) {
    const d = (a[i] - b[i]) * normScale;
    total += d * d;
  }
  return Math.sqrt(total) / normScale;
}
export function softmax(x: number[]) {
  const max = x[argmax(x)];
  const exps = x.map((z) => Math.exp(z - max));
  const total = sum(exps);
  return exps.map((v) => v / total);
}
export function take<T>(a: readonly T[], indices: readonly number[]) {
  return indices.map((i) => a[i]);
}

// Match NumPy RandomState permutations for integer seeds.
export class Random {
  private words = new Uint32Array(624);
  private pos = 624;
  constructor(seed = Math.floor(Math.random() * 2 ** 32)) {
    check(
      integer(seed, "randomState", 0) < 2 ** 32,
      "randomState must fit in uint32",
    );
    this.words[0] = seed;
    for (let i = 1; i < 624; i++) {
      const v = this.words[i - 1];
      this.words[i] = Math.imul(1812433253, v ^ (v >>> 30)) + i;
    }
  }
  private next() {
    const a = this.words;
    if (this.pos === 624) {
      for (let i = 0; i < 624; i++) {
        const y = (a[i] & 0x80000000) | (a[(i + 1) % 624] & 0x7fffffff);
        a[i] = a[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
      }
      this.pos = 0;
    }
    let v = a[this.pos++];
    v ^= v >>> 11;
    v ^= (v << 7) & 0x9d2c5680;
    v ^= (v << 15) & 0xefc60000;
    return (v ^ (v >>> 18)) >>> 0;
  }
  uniform() {
    return (
      ((this.next() >>> 5) * 67108864 + (this.next() >>> 6)) / 9007199254740992
    );
  }
  index(n: number) {
    const mask = 2 ** Math.ceil(Math.log2(n)) - 1;
    let v;
    do {
      v = (this.next() & mask) >>> 0;
    } while (v >= n);
    return v;
  }
  shuffle<T>(a: T[]) {
    for (let i = a.length - 1; i > 0; i--) {
      const j = this.index(i + 1);
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
}
