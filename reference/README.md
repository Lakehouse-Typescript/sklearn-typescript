# Compare with scikit-learn

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

Run the comparison from the package root. The recorded cases use scikit-learn 1.10.0. Run the local generator in an isolated Python environment to compare more seeds.

```sh
npm ci
npm run build
python3 -m venv .venv
.venv/bin/python -m pip install scikit-learn==1.10.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python reference/generate.py 100 > /tmp/sklearn-reference.json
node reference/compare.mjs < /tmp/sklearn-reference.json
```

Each seed supplies 35 comparisons covering data splits, pipeline scores, learned coefficients, predicted probabilities, tree and forest predictions, scaling, PCA, clustering and metrics. The checker requires matching array shapes. It bounds absolute error by `tolerance * (1 + abs(reference))`, with tolerance 1e-6 for iterative logistic probabilities and 1e-9 for other comparisons. The report gives the largest absolute difference by check.

The two seeds in `cases.json` run with `npm test`. To refresh them, run the generator with 2 seeds and direct its output to `reference/cases.json`. The larger run stays local. These sampled comparisons measure the exercised options and datasets. Floating-point ordering, tied splits and degenerate components can affect results on other inputs.

## End-to-end datasets

Use the packaged scikit-learn datasets to check a train, save, load and predict cycle. Iris and Wine use logistic regression. Diabetes uses ridge regression. Each model includes a standard scaler fitted on the training partition.

```sh
.venv/bin/python reference/datasets.py | node reference/datasets.mjs
```

The checker compares every held-out prediction with scikit-learn and checks the aggregate accuracy or R². It also requires identical predictions before and after the TypeScript JSON round trip.

## Local coverage

On Node.js 24, run `npm run coverage` to measure compiled library lines, branches and functions. The command builds the package and runs the same tests as `npm test`.

## Predict in Chromium with a fitted Python model

From a checkout, use the Python environment above and an optional local Playwright installation.

```sh
npm install --no-save --package-lock=false playwright-core
npx playwright-core install chromium
PYTHON=.venv/bin/python npm run test:python-browser
```

The comparison trains in Python and passes the exported JSON to Chromium.
It checks class order, predictions and every probability for binary classifiers,
multiclass Iris and mixed numeric and categorical columns, including an unseen
category and a missing value. Linear regression and a scaled Ridge pipeline use
held-out Diabetes rows. Maximum absolute errors for regression predictions and
class probabilities must stay below 1e-10. Set `CHROMIUM_BIN` to use an existing
browser executable.
