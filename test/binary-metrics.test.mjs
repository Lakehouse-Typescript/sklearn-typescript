import assert from "node:assert/strict";
import test from "node:test";
import { precisionScore, recallScore, f1Score } from "../dist/index.js";

test("numeric positive labels select either boolean class", () => {
  const truth = [false, false, true];
  const guesses = [false, true, true];
  for (const [score, expected] of [
    [precisionScore, 1],
    [recallScore, 0.5],
    [f1Score, 2 / 3],
  ]) {
    assert.equal(score(truth, guesses, { posLabel: 0 }), expected);
    assert.equal(score(truth, guesses, { posLabel: false }), expected);
    assert.equal(
      score(truth, guesses),
      score(truth, guesses, { posLabel: true }),
    );
    assert.equal(score([false], [false], { posLabel: 0 }), 1);
    assert.equal(score([false], [false]), 0);
    assert.equal(score(["a"], ["b"], { posLabel: "b" }), 0);
    assert.throws(() => score([1, 0], [1, 2]), /multiple classes/);
    assert.throws(() => score([2], [3]), /posLabel/);
    assert.throws(() => score([1], [true]), /one type/);
    assert.throws(() => score([1], [NaN]), /one type/);
    assert.throws(() => score([1], []), /aligned/);
  }
});
