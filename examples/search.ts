import {
  GridSearchCV,
  Pipeline,
  Ridge,
  StandardScaler,
  LogisticRegression,
  crossValPredict,
  saveModel,
  loadModel,
  type Matrix,
} from "sklearn-typescript";

const x: Matrix = [
  [1, 0],
  [2, 1],
  [3, 0],
  [4, 1],
  [5, 0],
  [6, 1],
];
const y = [3, 7, 9, 13, 15, 19];
const search = new GridSearchCV(
  ({ alpha }: { alpha: number }) =>
    new Pipeline([new StandardScaler()], new Ridge({ alpha })),
  { alpha: [0, 0.1, 1, 10] },
  { cv: 3 },
).fit(x, y);
const predictions: number[] = search.predict([[7, 0]]);
console.log(search.bestParams_, predictions);

const model = new Pipeline(
  [new StandardScaler()],
  new LogisticRegression<string>(),
);
const labels = ["low", "low", "low", "high", "high", "high"];
const heldOut: string[] = crossValPredict(model, x, labels, { cv: 3 });
const loaded = loadModel(saveModel(model.fit(x, labels)));
if (loaded instanceof Pipeline) console.log(heldOut, loaded.predict([[2, 0]]));

if (search.bestEstimator_)
  console.log(loadModel(saveModel(search.bestEstimator_)).constructor.name);
