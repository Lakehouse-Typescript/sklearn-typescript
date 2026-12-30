import { tableFromArrays } from "arrow-typescript";
import {
  LinearRegression,
  NamedPredictor,
  NamedTransformer,
  StandardScaler,
  loadNamedPredictor,
  loadNamedTransformer,
  saveModel,
} from "sklearn-typescript";

const deliveries = tableFromArrays({
  stops: [2, 1, 4, 3],
  distance: [1n, 2n, 3n, 4n],
  minutes: [5, 4, 11, 10],
});
const model = new NamedPredictor(new LinearRegression(), [
  "distance",
  "stops",
]).fit(deliveries, "minutes");
const estimates: number[] = model.predict(deliveries.batches[0]);
const restored = loadNamedPredictor(saveModel(model));
console.log(estimates); // [5, 4, 11, 10]
console.log(restored.predict([{ stops: 2, distance: 3, route: "A" }])); // [7]

const scaler = new NamedTransformer(new StandardScaler(), [
  "distance",
  "stops",
]);
const training: number[][] = scaler.fitTransform(deliveries);
const preprocess = loadNamedTransformer(saveModel(scaler));
console.log(
  preprocess.getFeatureNamesOut(),
  training,
  preprocess.transform([{ stops: 1, distance: 3 }]),
);
