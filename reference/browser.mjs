import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright-core";

const folder = await mkdtemp(join(tmpdir(), "sklearn-export-"));
let browser;
try {
  const cases = JSON.parse(
    execFileSync(
      process.env.PYTHON || "python3",
      ["-B", "reference/export.py", folder],
      { encoding: "utf8" },
    ),
  );
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_BIN });
  const page = await browser.newPage();
  await page.route("**/*", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/")
      return route.fulfill({
        contentType: "text/html",
        body: "<!doctype html>",
      });
    if (/^\/dist\/[\w-]+\.js$/.test(path))
      return route.fulfill({ path: "." + path });
    if (/^\/[\w-]+\.json$/.test(path))
      return route.fulfill({ path: join(folder, path) });
    return route.abort();
  });
  await page.goto("https://predict.test/");
  for (const [name, expected] of Object.entries(cases)) {
    const actual = await page.evaluate(
      async ({ name, rows, named, transform }) => {
        const api = await import("/dist/index.js");
        const json = await (await fetch("/" + name + ".json")).text();
        if (transform) {
          const load = named ? api.loadNamedTransformer : api.loadTransformer;
          return { transformed: load(json).transform(rows) };
        }
        const model = (named ? api.loadNamedPredictor : api.loadPredictor)(
          json,
        );
        const predictions = model.predict(rows);
        if (model.task === "regression")
          return { task: model.task, predictions };
        return {
          task: model.task,
          labels: model.classes_,
          predictions,
          probabilities: model.predictProba(rows),
        };
      },
      {
        name,
        rows: expected.rows,
        named: expected.named,
        transform: !!expected.transformed,
      },
    );
    if (expected.transformed) {
      assert.equal(actual.transformed.length, expected.rows.length);
      let error = 0;
      for (const [i, row] of actual.transformed.entries()) {
        assert.equal(row.length, expected.transformed[i].length);
        for (const [j, value] of row.entries())
          error = Math.max(error, Math.abs(value - expected.transformed[i][j]));
      }
      assert.ok(error < 1e-10);
      console.log(name, {
        rows: expected.rows.length,
        maximumTransformError: error,
      });
      continue;
    }
    if (!expected.probabilities) {
      assert.equal(actual.task, "regression");
      assert.equal(actual.predictions.length, expected.rows.length);
      const maximumPredictionError = Math.max(
        ...actual.predictions.map((value, i) =>
          Math.abs(value - expected.predictions[i]),
        ),
      );
      assert.ok(maximumPredictionError < 1e-10);
      console.log(name, { rows: expected.rows.length, maximumPredictionError });
      continue;
    }
    assert.equal(actual.task, "classification");
    assert.deepEqual(actual.labels, expected.labels);
    assert.deepEqual(actual.predictions, expected.predictions);
    assert.equal(actual.probabilities.length, expected.rows.length);
    let error = 0;
    for (const [i, row] of actual.probabilities.entries()) {
      assert.equal(row.length, expected.labels.length);
      for (const [j, p] of row.entries())
        error = Math.max(error, Math.abs(p - expected.probabilities[i][j]));
    }
    assert.ok(error < 1e-10);
    console.log(name, {
      rows: expected.rows.length,
      maximumProbabilityError: error,
    });
  }
} finally {
  await browser?.close();
  await rm(folder, { recursive: true, force: true });
}
