import {
  argmax,
  check,
  fitted,
  type Matrix,
  type Label,
  type Table,
  type Transformer,
  type Predictor,
} from "./core.js";
import { accuracyScore, r2Score } from "./metrics.js";

export abstract class Transform<
  X extends Table = Matrix,
> implements Transformer<X> {
  nFeaturesIn_?: number;
  abstract fit(x: X): this;
  abstract transform(x: X): number[][];
  abstract clone(): Transform<X>;
  fitTransform(x: X) {
    return this.fit(x).transform(x);
  }
  getFeatureNamesOut(names?: readonly string[]): string[] {
    const width = fitted(this.nFeaturesIn_);
    if (names === undefined)
      return Array.from({ length: width }, (_, j) => "x" + j);
    check(
      Array.isArray(names) &&
        names.length === width &&
        names.every((name) => typeof name === "string"),
      "Expected one name per feature",
    );
    return [...names];
  }
}
export abstract class Classifier<T extends Label> implements Predictor<T> {
  readonly task = "classification";
  classes_?: T[];
  nFeaturesIn_?: number;
  abstract fit(x: Matrix, y: readonly T[]): this;
  abstract predictProba(x: Matrix): number[][];
  abstract clone(): Classifier<T>;
  predict(x: Matrix) {
    const c = fitted(this.classes_);
    return this.predictProba(x).map((row) => c[argmax(row)]);
  }
  score(x: Matrix, y: readonly T[]) {
    return accuracyScore(y, this.predict(x));
  }
}
export abstract class Regressor implements Predictor<number> {
  readonly task = "regression";
  nFeaturesIn_?: number;
  abstract fit(x: Matrix, y: readonly number[]): this;
  abstract predict(x: Matrix): number[];
  abstract clone(): Regressor;
  score(x: Matrix, y: readonly number[]) {
    return r2Score(y, this.predict(x));
  }
}
