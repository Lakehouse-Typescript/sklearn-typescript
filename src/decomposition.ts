import { Transform } from "./base.js";
import {
  argmax,
  check,
  dot,
  fitted,
  integer,
  matrix,
  sum,
  type Matrix,
} from "./core.js";
import { svd } from "./linalg.js";
export class PCA extends Transform {
  components_?: number[][];
  mean_?: number[];
  singularValues_?: number[];
  explainedVariance_?: number[];
  explainedVarianceRatio_?: number[];
  constructor(
    readonly options: { nComponents?: number; whiten?: boolean } = {},
  ) {
    super();
  }
  clone() {
    return new PCA({ ...this.options });
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    super.getFeatureNamesOut(names);
    return fitted(this.components_).map((_, j) => "pca" + j);
  }
  fit(x: Matrix) {
    const p = matrix(x),
      max = Math.min(p, x.length);
    check(x.length > 1, "PCA needs at least two samples");
    let k = this.options.nComponents ?? max;
    check(
      k > 0 && k <= max,
      "nComponents must be positive and at most min(samples, features)",
    );
    if (k >= 1) integer(k, "nComponents");
    const { right, singular, means } = svd(x, true);
    const variances = singular.map((s) => (s * s) / (x.length - 1));
    const total = sum(variances);
    const ratios = variances.map((v) => (total ? v / total : 0));
    if (k < 1) {
      const target = k;
      k = 0;
      let cumulative = 0;
      while (cumulative <= target && k < max) cumulative += ratios[k++];
    }
    this.components_ = right
      .slice(0, k)
      .map((col) =>
        col[argmax(col.map(Math.abs))] < 0 ? col.map((v) => -v) : col,
      );
    this.mean_ = means;
    this.nFeaturesIn_ = p;
    this.singularValues_ = singular.slice(0, k);
    this.explainedVariance_ = variances.slice(0, k);
    this.explainedVarianceRatio_ = ratios.slice(0, k);
    return this;
  }
  private scale(i: number) {
    return this.options.whiten
      ? Math.max(Number.EPSILON, Math.sqrt(this.explainedVariance_![i]))
      : 1;
  }
  transform(x: Matrix) {
    matrix(x, fitted(this.nFeaturesIn_));
    return x.map((row) => {
      const centered = row.map((v, j) => v - this.mean_![j]);
      return this.components_!.map(
        (axis, i) => dot(centered, axis) / this.scale(i),
      );
    });
  }
  inverseTransform(x: Matrix) {
    matrix(x, fitted(this.components_).length);
    return x.map((row) =>
      this.mean_!.map((m, j) =>
        row.reduce(
          (s, v, i) => s + v * this.scale(i) * this.components_![i][j],
          m,
        ),
      ),
    );
  }
}
