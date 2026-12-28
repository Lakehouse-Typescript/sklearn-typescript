import {
  check,
  columns,
  dot,
  finite,
  mean,
  range,
  zeros,
  type Matrix,
} from "./core.js";

// One-sided Jacobi SVD keeps small singular values that are lost in XᵀX.
// Rotate the smaller dimension for wide inputs.
export function svd(x: Matrix, center: boolean) {
  const wide = x.length < x[0].length;
  const a = wide ? x.map((row) => [...row]) : columns(x);
  // Center the SVD's private working copy in its final orientation. Tall
  // matrices already have one work vector per feature, ready for mean().
  const means = center ? (wide ? columns(x) : a).map(mean) : zeros(x[0].length);
  if (center) {
    for (let i = 0; i < a.length; i++) {
      const vector = a[i];
      for (let j = 0; j < vector.length; j++) vector[j] -= means[wide ? j : i];
    }
  }
  const k = a.length;
  let scale = 0;
  for (const col of a)
    for (const val of col) scale = Math.max(scale, Math.abs(val));
  scale = finite(scale, "SVD input scale") || 1;
  for (const col of a) for (let j = 0; j < col.length; j++) col[j] /= scale;
  // Directions below machine precision can rotate indefinitely in null spaces.
  const floor = Number.EPSILON ** 2;
  const v = range(k).map((i) => range(k).map((j) => Number(i === j)));
  function rotate(left: number[], right: number[], c: number, s: number) {
    for (let i = 0; i < left.length; i++) {
      const l = left[i],
        r = right[i];
      left[i] = l * c - r * s;
      right[i] = l * s + r * c;
    }
  }
  for (let sweep = 0; sweep < 100; sweep++) {
    let changed = false;
    for (let i = 0; i < k; i++)
      for (let j = i + 1; j < k; j++) {
        const aa = dot(a[i], a[i]),
          bb = dot(a[j], a[j]),
          ab = dot(a[i], a[j]);
        if (
          Math.min(aa, bb) <= floor ||
          Math.abs(ab) <= Number.EPSILON * Math.sqrt(aa) * Math.sqrt(bb) * 4
        )
          continue;
        const z = (bb - aa) / (2 * ab);
        const t = (z < 0 ? -1 : 1) / (Math.abs(z) + Math.hypot(1, z));
        const c = 1 / Math.hypot(1, t);
        rotate(a[i], a[j], c, t * c);
        rotate(v[i], v[j], c, t * c);
        changed = true;
      }
    if (!changed) break;
    check(sweep < 99, "SVD failed to converge");
  }
  const norms = a.map((col) =>
    finite(Math.sqrt(dot(col, col)), "Singular value"),
  );
  const order = range(k).sort((i, j) => norms[j] - norms[i]);
  const tol =
    norms[order[0]] * Math.max(x.length, x[0].length) * Number.EPSILON;
  const right: number[][] = [];
  const left: number[][] = [];
  for (const i of order) {
    let col = a[i];
    if (norms[i] > tol) {
      for (let j = 0; j < col.length; j++) col[j] /= norms[i];
    } else col.fill(0);
    if (wide && norms[i] <= tol) {
      // Complete an orthonormal basis for null directions in a wide PCA.
      for (let j = 0; j < col.length; j++) {
        col.fill(0);
        col[j] = 1;
        for (const prev of right) {
          const weight = dot(col, prev);
          for (let f = 0; f < col.length; f++) col[f] -= weight * prev[f];
        }
        const norm = Math.sqrt(dot(col, col));
        if (norm > 1e-8) {
          col = col.map((t) => t / norm);
          break;
        }
      }
    }
    right.push(wide ? col : v[i]);
    left.push(wide ? v[i] : col);
  }
  return {
    right,
    left,
    means,
    singular: order.map((i) => finite(norms[i] * scale, "Singular value")),
    tol: tol * scale,
  };
}
