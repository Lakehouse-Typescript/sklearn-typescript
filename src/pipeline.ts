import {
  aligned,
  check,
  fitted,
  matrix,
  shape,
  type Label,
  type Matrix,
  type Predictor,
  type Table,
  type Transformer,
} from "./core.js";
import { Transform } from "./base.js";

export type Step = Transformer<Matrix> | Transformer<Table>;
function run(steps: readonly Step[], x: Table, train: boolean) {
  let data = x as Matrix;
  for (const step of steps) {
    data = train ? step.fitTransform(data) : step.transform(data);
    aligned(data, x.length);
  }
  matrix(data);
  return data;
}
export class TransformerPipeline extends Transform<Table> {
  steps_?: Step[];
  constructor(readonly steps: readonly Step[]) {
    super();
  }
  clone(): TransformerPipeline {
    return new TransformerPipeline(this.steps.map((s) => s.clone()));
  }
  override getFeatureNamesOut(names?: readonly string[]) {
    let output = super.getFeatureNamesOut(names);
    for (const step of fitted(this.steps_)) {
      check(
        step.getFeatureNamesOut,
        "Expected a transformer with output names",
      );
      output = step.getFeatureNamesOut(output);
    }
    return output;
  }
  fit(x: Table) {
    const p = shape(x),
      steps = this.steps.map((s) => s.clone());
    run(steps, x, true);
    this.nFeaturesIn_ = p;
    this.steps_ = steps;
    return this;
  }
  transform(x: Table) {
    shape(x, fitted(this.nFeaturesIn_));
    return run(this.steps_!, x, false).map((row) => [...row]);
  }
}

export class Pipeline<T extends Label = Label> implements Predictor<T, Table> {
  steps_?: Step[];
  estimator_?: Predictor<T>;
  nFeaturesIn_?: number;
  constructor(
    readonly steps: readonly Step[],
    readonly estimator: Predictor<T>,
  ) {}
  get task() {
    return this.estimator.task;
  }
  get classes_() {
    return this.estimator_?.classes_;
  }
  clone(): Pipeline<T> {
    return new Pipeline(
      this.steps.map((s) => s.clone()),
      this.estimator.clone(),
    );
  }
  fit(x: Table, y: readonly T[]) {
    const p = shape(x);
    aligned(y, x.length);
    const steps = this.steps.map((s) => s.clone());
    const model = this.estimator.clone().fit(run(steps, x, true), y);
    this.nFeaturesIn_ = p;
    this.steps_ = steps;
    this.estimator_ = model;
    return this;
  }
  transform(x: Table) {
    shape(x, fitted(this.nFeaturesIn_));
    return run(this.steps_!, x, false);
  }
  predict(x: Table) {
    return fitted(this.estimator_).predict(this.transform(x));
  }
  predictProba(x: Table) {
    const model = fitted(this.estimator_);
    check(model.predictProba, "The final estimator must support predictProba");
    return model.predictProba(this.transform(x));
  }
  score(x: Table, y: readonly T[]) {
    return fitted(this.estimator_).score(this.transform(x), y);
  }
}
