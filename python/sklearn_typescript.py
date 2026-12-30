"""Export fitted scikit-learn predictors and preprocessing steps for JavaScript."""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


def _labels(values):
    labels = values.tolist()
    kinds = set()
    for v in labels:
        if isinstance(v, bool):
            kinds.add(bool)
        elif isinstance(v, str):
            kinds.add(str)
        elif isinstance(v, (float, int)) and math.isfinite(v):
            if isinstance(v, int) and abs(v) >= 2**53:
                raise ValueError("Use strings for labels outside the safe integer range")
            kinds.add(float)
        else:
            raise ValueError("Expected string, boolean or finite numeric labels")
    if len(kinds) != 1:
        raise ValueError("Expected one label type per column")
    return labels


def _columns(model, selector):
    width = model.n_features_in_
    if isinstance(selector, slice):
        return list(range(width))[selector]
    if isinstance(selector, (int, str, np.integer)):
        selector = [selector]
    selector = list(selector)
    if selector and all(isinstance(v, (bool, np.bool_)) for v in selector):
        if len(selector) != width:
            raise ValueError("Invalid column mask")
        return [i for i, include in enumerate(selector) if include]
    names = list(getattr(model, "feature_names_in_", []))
    return [
        names.index(v) if isinstance(v, str) else range(width)[int(v)]
        for v in selector
    ]


def _transform(model):
    check_is_fitted(model)
    width = int(model.n_features_in_)
    state = dict(type=type(model).__name__, nFeaturesIn_=width, options={})
    if type(model) is Pipeline:
        state.update(type="TransformerPipeline", steps_=_steps(model.steps))
    elif type(model) is ColumnTransformer:
        if model.transformer_weights or model.remainder not in ("drop", "passthrough"):
            raise ValueError("Expected unweighted columns and drop or passthrough remainder")
        # Fitted passthrough steps may be represented by a FunctionTransformer.
        configured = {name: step for name, step, _ in model.transformers}
        groups = []
        for name, step, selector in model.transformers_:
            original = configured.get(name, model.remainder)
            columns = _columns(model, selector)
            if not columns or original == "drop":
                continue
            value = "passthrough" if original == "passthrough" else _transform(step)
            groups.append(dict(columns=columns, transformer=value))
        state.update(transformers_=groups, groupCount=len(groups))
    elif type(model) is StandardScaler:
        state.update(
            options=dict(withMean=model.with_mean, withStd=model.with_std),
            mean_=model.mean_.tolist() if model.with_mean else [0.] * width,
            var_=model.var_.tolist() if model.with_std else [0.] * width,
            scale_=model.scale_.tolist() if model.with_std else [1.] * width,
        )
    elif type(model) is SimpleImputer:
        if (model.add_indicator or callable(model.strategy)
                or not isinstance(model.missing_values, (float, np.floating))
                or not np.isnan(model.missing_values)):
            raise ValueError("Use numeric NaN imputation with the original feature width")
        if not all(isinstance(v, (int, float, np.number)) for v in model.statistics_):
            raise ValueError("Expected numeric imputation statistics")
        state.update(options=dict(strategy=model.strategy),
                     statistics_=model.statistics_.astype(float).tolist())
    elif type(model) is OneHotEncoder:
        if (model.min_frequency is not None or model.max_categories is not None
                or model.handle_unknown not in ("ignore", "error")
                or (model.drop is not None and
                    (not isinstance(model.drop, str) or model.drop not in ("first", "if_binary")))):
            raise ValueError("Use explicit categories and a supported drop and unknown policy")
        options = dict(handleUnknown=model.handle_unknown)
        if model.drop is not None:
            options["drop"] = model.drop
        state.update(options=options, categories_=[_labels(c) for c in model.categories_])
    else:
        raise TypeError(f"Unsupported transformer: {type(model).__name__}")
    return state


def _steps(steps):
    return [_transform(step) for _, step in steps if step not in (None, "passthrough")]


def _estimator(model):
    if type(model) not in (LinearRegression, Ridge, LogisticRegression):
        raise TypeError(f"Unsupported estimator: {type(model).__name__}")
    check_is_fitted(model)
    if type(model) in (LinearRegression, Ridge):
        if model.coef_.ndim != 1 or np.ndim(model.intercept_) != 0:
            raise ValueError("Fit regression with one target and a one-dimensional y")
        options = dict(fitIntercept=model.fit_intercept)
        if type(model) is Ridge:
            options["alpha"] = float(np.asarray(model.alpha).item())
        state = dict(
            type=type(model).__name__, nFeaturesIn_=int(model.n_features_in_),
            options=options, coef_=model.coef_.tolist(), intercept_=float(model.intercept_),
        )
        if hasattr(model, "rank_") and hasattr(model, "singular_"):
            state.update(rank_=int(model.rank_), singular_=model.singular_.tolist())
        return state

    labels = _labels(model.classes_)
    mode = getattr(model, "multi_class", "auto")
    if ((len(labels) > 2 and (mode == "ovr" or model.solver == "liblinear"))
            or (len(labels) == 2 and mode == "multinomial")):
        raise ValueError("Use binary sigmoid or multiclass softmax probabilities")
    n_iter = int(model.n_iter_.max())
    return dict(
        type="LogisticRegression", nFeaturesIn_=int(model.n_features_in_),
        options=dict(fitIntercept=model.fit_intercept, maxIter=int(model.max_iter),
                     tol=float(model.tol)),
        classes_=labels, coef_=model.coef_.tolist(), intercept_=model.intercept_.tolist(),
        nIter_=n_iter, converged_=n_iter < model.max_iter,
    )


def dumps(model, *, feature_names=None):
    """Export positional rows by default. Supply feature_names for records and Arrow."""
    transform = hasattr(model, "transform") and not hasattr(model, "predict")
    if transform:
        state = _transform(model)
    elif type(model) is Pipeline:
        check_is_fitted(model)
        state = dict(type="Pipeline", nFeaturesIn_=int(model.n_features_in_),
                     steps_=_steps(model.steps[:-1]), estimator_=_estimator(model.steps[-1][1]))
    else:
        state = _estimator(model)
    if feature_names is not None:
        if isinstance(feature_names, str):
            raise ValueError("Supply feature names in training column order")
        names = list(feature_names)
        width = state["nFeaturesIn_"]
        if (len(names) != width or not all(isinstance(v, str) and v for v in names)
                or len(set(names)) != width):
            raise ValueError("Supply one distinct nonempty name per input column")
        if hasattr(model, "feature_names_in_") and names != list(model.feature_names_in_):
            raise ValueError("Feature names must follow the fitted column order")
        if transform:
            state = dict(type="NamedTransformer", nFeaturesIn_=width,
                         featureNamesIn_=names, transformer_=state)
        else:
            state = dict(type="NamedPredictor", nFeaturesIn_=width,
                         featureNamesIn_=names, estimator_=state)
    return json.dumps(dict(format="sklearn-typescript", version=1, model=state),
                      allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def export_model(model, path, *, feature_names=None):
    """Write a fitted model to a UTF-8 JSON file."""
    Path(path).write_text(dumps(model, feature_names=feature_names), encoding="utf-8")
