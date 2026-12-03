"""
Read the /v3 `constraints` message (design/V3_CONSTRAINTS.md §3) into one weight per candidate.

Unity scores every mark against every recorded run and sends the fits. This module only matches the
rows to the backend's candidates and combines each row's fits into a weight w in [0, 1].
"""

from __future__ import annotations

import math

import torch

MIN_W = 0.5  # a candidate fits when w >= MIN_W (brief §4)
DECIMALS = 4  # parameter values are matched rounded to 4 dp, as Parex does (brief §3)


def combine_fits(fits: torch.Tensor) -> torch.Tensor:
    """(N, M) per-constraint fits -> (N,) weights. Product rule (brief §4); `min` is the
    alternative, not used now."""
    return fits.prod(dim=-1)


def _key(values) -> tuple:
    return tuple(round(float(v), DECIMALS) for v in values)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read_fits(message: dict, configs: list[dict]) -> tuple[torch.Tensor | None, dict]:
    """
    Match `fits.rows` to the candidates by parameter name and value, and combine each row's fits.

    Returns
    -------
    weights : (N,) tensor aligned with `configs`, or None when the message has no marks (an empty
              constraint list or no rows), meaning w = 1 everywhere. A candidate without a row has
              no recorded run and gets w = 0.
    counts  : the ack fields of brief §3: candidates, fitting, effective, missing, unmatched.

    Raises ValueError when the fits table can't be read; the caller keeps the previous weights.
    """
    fits = message.get("fits")
    if not isinstance(fits, dict):
        raise ValueError("'fits' must be an object")
    names = fits.get("params") or []
    ids = fits.get("constraints") or []
    rows = fits.get("rows") or []
    n = len(configs)
    if not ids or not rows:
        counts = {"candidates": n, "fitting": n, "effective": float(n), "missing": 0, "unmatched": 0}
        return None, counts

    keys = list(configs[0])
    if sorted(names) != sorted(keys):
        raise ValueError(f"fits.params {names} must name the init parameters {keys}")
    order = [names.index(k) for k in keys]  # rows may list the parameters in any order
    index = {_key(cfg[k] for k in keys): i for i, cfg in enumerate(configs)}

    table = torch.zeros(n, len(ids), dtype=torch.double)  # rows never sent stay 0 -> w = 0
    has_row = torch.zeros(n, dtype=torch.bool)
    unmatched = 0
    for r, row in enumerate(rows):
        p = row.get("p") if isinstance(row, dict) else None
        f = row.get("fit") if isinstance(row, dict) else None
        if not (isinstance(p, list) and len(p) == len(names) and all(map(_is_number, p))):
            raise ValueError(f"fits.rows[{r}].p must be {len(names)} numbers")
        if not (isinstance(f, list) and len(f) == len(ids)
                and all(_is_number(v) and 0 <= v <= 1 for v in f)):
            raise ValueError(f"fits.rows[{r}].fit must be {len(ids)} numbers in [0, 1]")
        i = index.get(_key(p[j] for j in order))
        if i is None:
            unmatched += 1  # a run the backend has no candidate for: ignored (brief §3)
            continue
        if has_row[i]:
            raise ValueError(f"fits.rows[{r}] repeats the layout {configs[i]}")
        has_row[i] = True
        table[i] = torch.tensor(f, dtype=torch.double)

    weights = combine_fits(table)
    counts = {
        "candidates": n,
        "fitting": int((weights >= MIN_W).sum()),
        "effective": round(float(weights.sum()), 3),
        "missing": int((~has_row).sum()),
        "unmatched": unmatched,
    }
    return weights, counts
