import assert from "node:assert/strict";
import { DataFrame } from "pandas-typescript";
import np from "numpy-typescript";
import { asMatrix, spatial } from "scipy-typescript";
import {
  KNeighborsRegressor,
  MinMaxScaler,
  SimpleImputer,
} from "sklearn-typescript";

const deliveries = new DataFrame({
  km: [10, 20, 30, 40],
  stops: [1, 2, null, 4],
  minutes: [20, 30, 40, 50],
});
const fields = ["km", "stops"];
const input = deliveries.toMatrix(fields, { naValue: NaN });
const imputer = new SimpleImputer({ strategy: "median" });
const complete = imputer.fitTransform(input);
assert.deepEqual(imputer.statistics_, np.nanmedian(input, 0).tolist());

// Fit on earlier deliveries and reuse both transformations for the next trip.
const scaler = new MinMaxScaler();
const features = scaler.fitTransform(complete);
const next = new DataFrame([{ stops: null, km: 25 }]);
const query = scaler.transform(
  imputer.transform(next.toMatrix(fields, { naValue: NaN })),
);

// Keep labels paired with features when reading a newest-first view.
const recent = asMatrix(np.array(features).slice("::-1", ":"));
const minutes = deliveries.get("minutes").values.toReversed();
const model = new KNeighborsRegressor({ nNeighbors: 2 }).fit(recent, minutes);
const [distances] = spatial.distance.cdist(query, recent);
const [nearest] = model.kneighbors(query).indices;
const [estimate] = model.predict(query);
assert.deepEqual(
  nearest.map((i) => minutes[i]).sort((a, b) => a - b),
  [30, 40],
);
assert.ok(nearest.every((i) => Math.abs(distances[i] - 1 / 6) < 1e-12));
assert.equal(estimate, 35);
console.log(`Estimated trip time: ${estimate} minutes`);
