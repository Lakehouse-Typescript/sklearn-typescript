import assert from "node:assert/strict";
import test from "node:test";
import { confusionMatrix } from "../dist/index.js";

test("explicit labels must include a true class, even if predictions match", () => {
  assert.throws(() => confusionMatrix([1, 2], [3, 3], [3, 4]), /true classes/);
});

test("subsets preserve label order and validate excluded rows", () => {
  assert.deepEqual(confusionMatrix([1, 2, 3, 3], [3, 1, 2, 3], [3, 1]), [
    [1, 0],
    [1, 0],
  ]);
  assert.deepEqual(confusionMatrix([1], [2], [1]), [[0]]);
  assert.throws(() => confusionMatrix([1, 2], [1, NaN], [1]));
  assert.throws(() => confusionMatrix([1], [1], [1, 1]));
});
