"""Hyperparameter search with Optuna, used by the train stage.

Each model entry in params.yaml (models) has a search space: a list of
values per hyperparameter. The search picks which combinations to train:

    search: grid   every combination once (Optuna's GridSampler)
    search: tpe    n_iter distinct combinations chosen by Optuna's TPE
                   sampler, seeded, each guided by the results of the
                   trials before it

Every trial is evaluated by the caller (train on train, validation
PR-AUC); the search only decides what to try next. Values are suggested by
their position in the list, so lists such as hidden_layer_sizes [128, 64]
or blend weights work as values. A combination TPE proposes again is not
retrained: it gets its earlier score, and the search goes on until n_iter
distinct combinations have been tried.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

import optuna

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MAX_TRIES_PER_TRIAL = 20  # proposals allowed per distinct combination


def n_trials(spec: dict[str, Any]) -> int:
    """How many distinct combinations the entry's search tries."""
    space = spec.get("space", {})
    total = math.prod(len(v) for v in space.values()) if space else 1
    if spec.get("search", "grid") == "grid":
        return total
    return min(int(spec.get("n_iter", 10)), total)


def sampler_for(spec: dict[str, Any], seed: int) -> optuna.samplers.BaseSampler:
    """GridSampler for search: grid, seeded TPESampler otherwise."""
    space = spec.get("space", {})
    if spec.get("search", "grid") == "grid":
        return optuna.samplers.GridSampler(
            {k: list(range(len(v))) for k, v in space.items()}, seed=seed)
    return optuna.samplers.TPESampler(seed=seed)


def search(name: str, spec: dict[str, Any], seed: int,
           evaluate: Callable[[int, dict[str, Any]], float]) -> optuna.Study:
    """Run the entry's search; evaluate(trial_number, hp) trains one model
    and returns its validation PR-AUC. Returns the Optuna study."""
    space = spec.get("space", {})
    keys = list(space)
    study = optuna.create_study(
        study_name=name, direction="maximize",
        sampler=sampler_for(spec, seed) if keys else None)
    if not keys:  # nothing to tune: one model with the defaults
        study.optimize(lambda trial: evaluate(0, {}), n_trials=1)
        return study
    wanted = n_trials(spec)
    seen: dict[tuple[int, ...], float] = {}

    def objective(trial: optuna.Trial) -> float:
        idx = tuple(trial.suggest_categorical(k, list(range(len(space[k]))))
                    for k in keys)
        if idx not in seen:  # a repeat reuses its score, trains nothing
            hp = {k: space[k][i] for k, i in zip(keys, idx)}
            seen[idx] = evaluate(len(seen), hp)
        return seen[idx]

    def stop_when_done(study: optuna.Study, trial: Any) -> None:
        if len(seen) >= wanted:
            study.stop()

    study.optimize(objective, n_trials=wanted * MAX_TRIES_PER_TRIAL,
                   callbacks=[stop_when_done])
    logger.info("%s: %d combinations tried in %d Optuna trials (best "
                "validation PR-AUC %.4f)", name, len(seen), len(study.trials),
                study.best_value)
    return study
