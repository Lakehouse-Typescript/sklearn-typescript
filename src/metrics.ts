import {
  aligned,
  check,
  encode,
  matrix,
  mean,
  numeric,
  range,
  sum,
  unique,
  validateLabels,
  zeros,
  type Label,
  type Matrix,
} from "./core.js";

function paired(a: readonly Label[], b: readonly Label[]) {
  aligned(b, a.length);
  return unique([...a, ...b]);
}
export function accuracyScore(a: readonly Label[], b: readonly Label[]) {
  aligned(a, b.length);
  aligned(b, a.length);
  validateLabels(a, a[0]);
  validateLabels(b, a[0]);
  return a.reduce<number>((s, v, i) => s + Number(v === b[i]), 0) / a.length;
}
export function confusionMatrix(
  a: readonly Label[],
  b: readonly Label[],
  labels?: readonly Label[],
) {
  const order = labels ?? paired(a, b);
  if (labels !== undefined) {
    aligned(a, b.length);
    aligned(b, a.length);
    validateLabels(a, a[0]);
    validateLabels(b, a[0]);
    check(unique(labels).length === labels.length, "Labels must be distinct");
  }
  const index = new Map(order.map((v, i) => [v, i]));
  if (labels !== undefined)
    check(
      a.some((label) => index.has(label)),
      "At least one label must occur in the true classes",
    );
  const counts = order.map(() => zeros(order.length));
  for (let i = 0; i < a.length; i++) {
    const j = index.get(a[i]),
      k = index.get(b[i]);
    if (j !== undefined && k !== undefined) counts[j][k]++;
  }
  return counts;
}
export interface AverageOptions {
  average?: "binary" | "macro" | "micro" | "weighted";
  posLabel?: Label;
}
function classCounts(a: readonly Label[], b: readonly Label[]) {
  const labels = paired(a, b);
  const index = new Map(labels.map((label, i) => [label, i]));
  const support = zeros(labels.length),
    predicted = zeros(labels.length),
    correct = zeros(labels.length);
  for (let i = 0; i < a.length; i++) {
    const actual = index.get(a[i])!,
      guess = index.get(b[i])!;
    support[actual]++;
    predicted[guess]++;
    if (actual === guess) correct[actual]++;
  }
  return { labels, support, predicted, correct };
}
function measure(
  a: readonly Label[],
  b: readonly Label[],
  mode: "precision" | "recall" | "f1",
  { average = "binary", posLabel = 1 }: AverageOptions,
) {
  if (average === "micro") return accuracyScore(a, b);
  function score(tp: number, actual: number, guessed: number) {
    const d =
      mode === "f1"
        ? actual + guessed
        : mode === "precision"
          ? guessed
          : actual;
    return d ? ((mode === "f1" ? 2 : 1) * tp) / d : 0;
  }
  if (average === "binary") {
    aligned(a, b.length);
    aligned(b, a.length);
    validateLabels(a, a[0]);
    validateLabels(b, a[0]);
    if (typeof a[0] === "boolean" && (posLabel === 0 || posLabel === 1)) {
      posLabel = Boolean(posLabel);
    }

    // Only the positive class needs counts. Track one other label to
    // distinguish an absent positive class from a multiclass input.
    const invalidLabels =
      "Specify posLabel for binary scores or choose macro, weighted or micro averaging for multiple classes";
    let other: Label | undefined;
    let actual = 0,
      guessed = 0,
      tp = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] === posLabel) {
        actual++;
        if (b[i] === posLabel) {
          tp++;
        }
      } else {
        other ??= a[i];
        check(other === a[i], invalidLabels);
      }
      if (b[i] === posLabel) {
        guessed++;
      } else {
        other ??= b[i];
        check(other === b[i], invalidLabels);
      }
    }
    return score(tp, actual, guessed);
  }
  const { support, predicted, correct } = classCounts(a, b);
  const scores = correct.map((tp, i) => score(tp, support[i], predicted[i]));
  if (average === "macro") return mean(scores);
  check(average === "weighted", "Unknown averaging mode");
  return sum(scores.map((v, i) => v * support[i])) / a.length;
}
export function precisionScore(
  a: readonly Label[],
  b: readonly Label[],
  options: AverageOptions = {},
) {
  return measure(a, b, "precision", options);
}
export function recallScore(
  a: readonly Label[],
  b: readonly Label[],
  options: AverageOptions = {},
) {
  return measure(a, b, "recall", options);
}
export function f1Score(
  a: readonly Label[],
  b: readonly Label[],
  options: AverageOptions = {},
) {
  return measure(a, b, "f1", options);
}
export function balancedAccuracyScore(
  a: readonly Label[],
  b: readonly Label[],
) {
  const { support, correct } = classCounts(a, b);
  return mean(correct.flatMap((n, i) => (support[i] ? [n / support[i]] : [])));
}
export function logLoss(
  y: readonly Label[],
  proba: Matrix,
  labels: readonly Label[] = unique(y),
) {
  const p = matrix(proba);
  aligned(y, proba.length);
  unique(y);
  check(
    unique(labels).length === p && labels.length === p && p >= 2,
    "Provide one probability column per class",
  );
  const index = new Map(labels.map((v, i) => [v, i]));
  return mean(
    proba.map((row, i) => {
      const j = index.get(y[i]);
      check(
        j !== undefined &&
          row.every((v) => v >= 0 && v <= 1) &&
          Math.abs(sum(row) - 1) < 1e-7,
        "Invalid probabilities or unknown class",
      );
      return -Math.log(
        Math.min(1 - Number.EPSILON, Math.max(Number.EPSILON, row[j])),
      );
    }),
  );
}
export function rocAucScore(y: readonly Label[], scores: readonly number[]) {
  numeric(scores, y.length);
  const { classes, codes } = encode(y, y.length);
  check(classes.length === 2, "ROC AUC requires two classes");
  const order = range(y.length).sort((a, b) => scores[a] - scores[b]);
  let wins = 0,
    negative = 0;
  for (let i = 0; i < order.length;) {
    let j = i,
      pos = 0;
    while (j < order.length && scores[order[j]] === scores[order[i]])
      pos += codes[order[j++]];
    const neg = j - i - pos;
    wins += pos * (negative + neg / 2);
    negative += neg;
    i = j;
  }
  return wins / (negative * (order.length - negative));
}
// Keep a scaled sum so the mean, root and ratio can each be
// calculated before restoring units. Each rescaling uses a ratio at most one.
function scaledDifferences(
  a: readonly number[],
  b: readonly number[] | number,
  power: 1 | 2,
) {
  let scale = 0,
    sum = 0,
    drift = 0;
  for (let i = 0; i < a.length; i++) {
    const y = typeof b === "number" ? b : b[i];
    const delta = Math.abs(a[i] - y);
    if (delta === 0) continue;
    if (delta > scale) {
      const next = Math.min(delta, Number.MAX_VALUE);
      const ratio = scale / next;
      sum *= power === 1 ? ratio : ratio * ratio;
      if (typeof b === "number") drift *= ratio;
      scale = next;
    }
    const scaled = Number.isFinite(delta)
      ? delta / scale
      : Math.abs(a[i] / scale - y / scale);
    sum += power === 1 ? scaled : scaled * scaled;
    if (typeof b === "number") drift += a[i] < y ? -scaled : scaled;
  }
  // A scalar reference is the rounded target mean. The signed residuals
  // recover the exact spread when that mean lies between adjacent floats.
  if (typeof b === "number")
    sum = Math.max(0, sum - (drift / a.length) * drift);
  return { scale, sum };
}
function residuals(a: readonly number[], b: readonly number[], power: 1 | 2) {
  numeric(a, b.length);
  numeric(b, a.length);
  return scaledDifferences(a, b, power);
}
export function meanSquaredError(a: readonly number[], b: readonly number[]) {
  const { scale, sum } = residuals(a, b, 2);
  return (sum / a.length) * scale * scale;
}
export function rootMeanSquaredError(
  a: readonly number[],
  b: readonly number[],
) {
  const { scale, sum } = residuals(a, b, 2);
  return Math.sqrt(sum / a.length) * scale;
}
export function meanAbsoluteError(a: readonly number[], b: readonly number[]) {
  const { scale, sum } = residuals(a, b, 1);
  return (sum / a.length) * scale;
}
export function r2Score(a: readonly number[], b: readonly number[]) {
  const residual = residuals(a, b, 2);
  if (a.length < 2) return NaN;
  const total = scaledDifferences(a, mean(a), 2);
  if (!total.sum) return Number(!residual.sum);
  const ratio = residual.scale / total.scale;
  return 1 - (residual.sum / total.sum) * ratio * ratio;
}
