# -*- coding: utf-8 -*-
""" CA--DRZ zoning and governance run.
Outputs are written to ``--out`` (default: ``results`` beside this file).
Only numpy, pandas and openpyxl are required.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


LIMIT_DEFAULT = 0.20
DELTA_DEFAULT = 0.001
DAYS_PER_YEAR = 365.0
N_DRAWS_DEFAULT = 500
T_DEFAULT = 10

V, WM, AF, FS = 1, 2, 4, 8
FX = 6.7261
FIRST = {V: 15.0, WM: 65.0, AF: 204.0, FS: 190.0}
RECUR = {V: 15.0, WM: 65.0, AF: 0.0, FS: 190.0}

FEATURES = ("CD", "PH", "SOM", "F_atm")
SIG_NAMES = (
    "Buffered/low-risk", "Acidity-enabled", "Soil-stock",
    "Soil stock-acidity", "Atmospheric-exposure", "Mixed soil-atmosphere",
)
SIG_CODE = {name: i + 1 for i, name in enumerate(SIG_NAMES)}
UNIT_NAMES = (
    "All", "S1", "S2", "E1", "E2", "E3", "L1", "L2", "C1", "C2",
    "C3", "C4", "C5",
)

GRID_REQUIRED = {
    "cell_index", "row", "column", "lon", "lat", "x", "y", "soil0",
    "rice0", "ph", "som", "atmosphere", "irrigation", "fertilizer",
    "manure", "leach_relative", "runoff_relative", "current_prob_ref",
    "current_signature_ref", "current_high_ref", "zone_ref", "unit_ref",
    "pmax_ref", "bootstrap_high_bits",
}
DRAW_COLUMNS = {
    "single_yield_kg_ha", "annual_double_rice_yield_kg_ha",
    "exposure_single_days", "exposure_first_days", "exposure_second_days",
    "f_int", "f_lg", "leach_domain_mean_g_ha_yr",
    "runoff_domain_mean_g_ha_yr", "bulk_density_g_cm3", "tillage_depth_cm",
    "beta_logcd", "beta_interaction",
}


def _required_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _num(frame: pd.DataFrame, columns: set[str] | list[str], name: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            bad = int(values.isna().sum())
            raise ValueError(f"{name}.{column} has {bad} non-numeric values")
        frame[column] = values


def _config(config_frame: pd.DataFrame) -> dict[str, float]:
    _required_columns(config_frame, {"key", "value"}, "Config")
    result: dict[str, float] = {}
    for key, value in zip(config_frame["key"], config_frame["value"]):
        key = str(key).strip()
        if not key:
            continue
        try:
            result[key] = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Config value for {key!r} is not numeric") from exc
    required = {"cell_area_ha", "ph_median", "delta", "grain_limit", "draws", "years"}
    missing = sorted(required.difference(result))
    if missing:
        raise ValueError(f"Config is missing keys: {', '.join(missing)}")
    return result


def load_inputs(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], pd.DataFrame | None]:
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")
    sheets = set(pd.ExcelFile(path, engine="openpyxl").sheet_names)
    required_sheets = {"Grid", "TreeRules", "Draws", "Config"}
    missing = sorted(required_sheets.difference(sheets))
    if missing:
        raise ValueError(f"Workbook is missing sheets: {', '.join(missing)}")

    # Explicit dtype is important: leading zeros in the 500-character bit
    # strings are part of the accepted-draw order.
    grid = pd.read_excel(
        path, sheet_name="Grid", engine="openpyxl",
        dtype={"bootstrap_high_bits": str},
    )
    rules = pd.read_excel(path, sheet_name="TreeRules", engine="openpyxl")
    draws = pd.read_excel(path, sheet_name="Draws", engine="openpyxl")
    config_frame = pd.read_excel(path, sheet_name="Config", engine="openpyxl")
    reference = (
        pd.read_excel(path, sheet_name="ScenarioReference", engine="openpyxl")
        if "ScenarioReference" in sheets else None
    )

    _required_columns(grid, GRID_REQUIRED, "Grid")
    _required_columns(rules, {"leaf_id", "conditions_json", "n", "risk", "signature"}, "TreeRules")
    _required_columns(draws, DRAW_COLUMNS, "Draws")
    _num(
        grid,
        GRID_REQUIRED.difference({"bootstrap_high_bits"}),
        "Grid",
    )
    _num(rules, {"leaf_id", "n", "risk"}, "TreeRules")
    _num(draws, DRAW_COLUMNS, "Draws")
    grid = grid.reset_index(drop=True)
    rules = rules.reset_index(drop=True)
    draws = draws.reset_index(drop=True)
    if len(draws) != int(round(_config(config_frame).get("draws", N_DRAWS_DEFAULT))):
        raise ValueError(f"Draws has {len(draws)} rows, inconsistent with Config.draws")
    return grid, rules, draws, _config(config_frame), reference


def parse_conditions(value: Any) -> list[tuple[str, str, float]]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    if parsed is None:
        return []
    conditions: list[tuple[str, str, float]] = []
    for item in parsed:
        if len(item) != 3:
            raise ValueError(f"Invalid tree condition: {item!r}")
        feature, op, threshold = str(item[0]), str(item[1]), float(item[2])
        if feature not in FEATURES or op not in {"<=", ">"}:
            raise ValueError(f"Invalid tree condition: {item!r}")
        conditions.append((feature, op, threshold))
    return conditions


def infer_frozen_tree(grid: pd.DataFrame, rules: pd.DataFrame) -> dict[str, np.ndarray]:
    predictors = np.column_stack(
        [grid["soil0"], grid["ph"], grid["som"], grid["atmosphere"]]
    ).astype(np.float32)
    feature_index = {name: i for i, name in enumerate(FEATURES)}
    probability = np.full(len(grid), np.nan, dtype=np.float64)
    signature = np.zeros(len(grid), dtype=np.uint8)
    assigned = np.zeros(len(grid), dtype=np.uint8)
    parsed_rules: list[tuple[list[tuple[str, str, float]], float, int]] = []
    for _, row in rules.iterrows():
        conditions = parse_conditions(row["conditions_json"])
        leaf_signature = row["signature"]
        try:
            signature_code = int(leaf_signature)
        except (TypeError, ValueError):
            signature_code = SIG_CODE.get(str(leaf_signature).strip(), 0)
        if signature_code not in range(1, 7):
            raise ValueError(f"Unknown tree signature: {leaf_signature!r}")
        parsed_rules.append((conditions, float(row["risk"]), signature_code))

    for conditions, risk, signature_code in parsed_rules:
        mask = np.ones(len(grid), dtype=bool)
        for feature, op, threshold in conditions:
            values = predictors[:, feature_index[feature]]
            if op == "<=":
                mask &= values <= threshold
            else:
                mask &= values > threshold
        assigned += mask.astype(np.uint8)
        probability[mask] = risk
        signature[mask] = signature_code
    if np.any(assigned != 1):
        counts = {"unassigned": int(np.sum(assigned == 0)), "overlap": int(np.sum(assigned > 1))}
        raise ValueError(f"TreeRules do not partition Grid exactly once: {counts}")

    ph = grid["ph"].to_numpy(float)
    soil = grid["soil0"].to_numpy(float)
    screen = screening_threshold(ph)
    raw_high = probability >= 0.50
    down = np.isin(signature, [2, 6]) & (soil <= screen) & raw_high
    up = (signature == 1) & (soil > 1.0) & (~raw_high)
    current_high = (raw_high & ~down) | up
    signature[up] = 3
    return {
        "probability": probability,
        "signature": signature,
        "current_high": current_high,
        "screen": screen,
        "predictors_float32": predictors,
    }


def parse_bootstrap_bits(grid: pd.DataFrame, n_draws: int) -> np.ndarray:
    values: list[str] = []
    for value in grid["bootstrap_high_bits"].tolist():
        if pd.isna(value):
            raise ValueError("Grid.bootstrap_high_bits contains a missing value")
        text = str(value).strip()
        # A numeric all-zero Excel cell may round-trip as ``0``.  Padding is
        # safe only for that representation; nonzero strings retain order.
        if len(text) < n_draws and set(text) <= {"0", "1"}:
            text = text.zfill(n_draws)
        if len(text) != n_draws or set(text) - {"0", "1"}:
            raise ValueError("Every bootstrap_high_bits value must be a 500-character 0/1 string")
        values.append(text)
    raw = np.frombuffer("".join(values).encode("ascii"), dtype=np.uint8)
    return (raw.reshape(len(values), n_draws).T - ord("0")).astype(bool)


def screening_threshold(ph: np.ndarray) -> np.ndarray:
    return np.where(ph <= 5.5, 0.3, np.where(ph <= 6.5, 0.4, np.where(ph <= 7.5, 0.6, 0.8))).astype(float)


def control_threshold(ph: np.ndarray) -> np.ndarray:
    return np.where(ph <= 5.5, 1.5, np.where(ph <= 6.5, 2.0, np.where(ph <= 7.5, 3.0, 4.0))).astype(float)


def simulate_condelastic(
    vectors: dict[str, np.ndarray], draws: dict[str, np.ndarray], year: int,
    beta: np.ndarray | None = None, scale_atm: Any = 1.0,
    scale_irr: Any = 1.0, scale_fert: Any = 1.0, scale_manure: Any = 1.0,
    root_scale: Any = 1.0, keep_crop: bool = False,
) -> dict[str, np.ndarray]:
    n_cells = len(vectors["soil0"])
    beta_values = draws["beta"] if beta is None else np.asarray(beta, dtype=float)
    scale_atm = np.broadcast_to(np.asarray(scale_atm, dtype=float), n_cells)
    scale_irr = np.broadcast_to(np.asarray(scale_irr, dtype=float), n_cells)
    scale_fert = np.broadcast_to(np.asarray(scale_fert, dtype=float), n_cells)
    scale_manure = np.broadcast_to(np.asarray(scale_manure, dtype=float), n_cells)
    root_scale = np.broadcast_to(np.asarray(root_scale, dtype=float), n_cells)

    f_int = draws["f_int"][:, None]
    f_lg = draws["f_lg"][:, None]
    atm = vectors["atmosphere"][None, :]
    rice0 = vectors["rice0"][None, :]
    soil0 = vectors["soil0"][None, :]
    exposure_single = draws["exposure_single_days"][:, None] / DAYS_PER_YEAR
    exposure_annual = (
        draws["exposure_first_days"] + draws["exposure_second_days"]
    )[:, None] / DAYS_PER_YEAR
    leaf0 = np.minimum(
        atm * exposure_single * f_int * f_lg * 1000.0
        / draws["single_yield_kg_ha"][:, None], rice0,
    )
    root0 = np.maximum(rice0 - leaf0, 0.0)

    annual_total_grain = rice0 * draws["annual_yield_kg_ha"][:, None] / 1000.0
    annual_leaf_grain = np.minimum(atm * exposure_annual * f_int * f_lg, annual_total_grain)
    root_grain = np.maximum(annual_total_grain - annual_leaf_grain, 0.0)
    atm_soil = atm * scale_atm[None, :] - annual_leaf_grain * scale_atm[None, :]
    irrigation = vectors["irrigation"][None, :] * scale_irr[None, :]
    fertilizer = vectors["fertilizer"][None, :] * scale_fert[None, :]
    manure = vectors["manure"][None, :] * scale_manure[None, :]
    leach = draws["leach_domain_mean"][:, None] * draws["leach_relative"][None, :]
    runoff = draws["runoff_domain_mean"][:, None] * draws["runoff_relative"][None, :]
    net_load = atm_soil + irrigation + fertilizer + manure - root_grain - leach - runoff
    mass = draws["rho_bulk"][:, None] * draws["mixing_depth"][:, None] * 10.0
    delta_soil = net_load / mass
    soil_t = np.maximum(soil0 + float(year) * delta_soil, 0.0)
    ratio = (soil_t + DELTA_DEFAULT) / (soil0 + DELTA_DEFAULT)

    beta_pow = beta_values[:, None] if beta_values.ndim == 1 else beta_values
    root_t = np.maximum(
        (root0 + DELTA_DEFAULT) * np.power(ratio, beta_pow)
        * root_scale[None, :] - DELTA_DEFAULT, 0.0,
    )
    leaf_t = leaf0 * scale_atm[None, :]
    crop_t = root_t + leaf_t
    result: dict[str, np.ndarray] = {
        "risk": np.mean(crop_t >= LIMIT_DEFAULT, axis=0).astype(np.float32),
        "soil_median": np.median(soil_t, axis=0).astype(np.float32),
        "delta_soil_median": np.median(delta_soil, axis=0).astype(np.float32),
        "crop_median": np.median(crop_t, axis=0).astype(np.float32),
        "crop_mean": np.mean(crop_t, axis=0).astype(np.float32),
        "leaf_mean": np.mean(leaf_t, axis=0).astype(np.float32),
        "leaf0_median": np.median(leaf0, axis=0).astype(np.float32),
        "annual_grain_removal_draws": annual_total_grain.astype(np.float32),
        "annual_leaf_grain_draws": annual_leaf_grain.astype(np.float32),
        "root_grain_draws": root_grain.astype(np.float32),
        "leach_draws": leach.astype(np.float32),
        "runoff_draws": runoff.astype(np.float32),
        "atm_soil_draws": atm_soil.astype(np.float32),
    }
    if keep_crop:
        result["crop_draws"] = crop_t.astype(np.float32)
        result["soil_draws"] = soil_t.astype(np.float32)
        result["delta_draws"] = delta_soil.astype(np.float32)
    return result


def quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()), "median": float(np.median(values)),
        "p025": float(np.quantile(values, 0.025)),
        "p975": float(np.quantile(values, 0.975)),
    }


def add_fields(row: dict[str, Any], prefix: str, values: np.ndarray) -> None:
    row.update({f"{prefix}_{key}": value for key, value in quantiles(values).items()})


def factor(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.uint8)
    result = np.ones(actions.size, dtype=float)
    af = (actions & AF) > 0
    fs = (actions & FS) > 0
    result[af & fs] *= 0.11 / 0.84
    result[af & ~fs] *= 0.43 / 0.84
    result[fs & ~af] *= 1.0 - 0.307
    result[(actions & V) > 0] *= 0.70
    result[(actions & WM) > 0] *= 0.677
    return result


def plan_cost(actions: np.ndarray, discount: np.ndarray) -> np.ndarray:
    first = np.zeros(actions.size, dtype=float)
    annual = np.zeros(actions.size, dtype=float)
    for bit in FIRST:
        active = (actions & bit) > 0
        first[active] += FIRST[bit]
        annual[active] += RECUR[bit]
    return first + annual * discount[1:].sum()


def rescue(cost_state: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, -1.15 + 1.51 * (1.0 - np.exp(-4e-4 * cost_state)))


def tier(cd: np.ndarray, limit: float) -> np.ndarray:
    return np.where(cd < limit, 0.0, np.where(cd < 0.3, 4500.0, np.where(cd < 0.4, 7500.0, 15000.0)))


def loss(cd: np.ndarray, limit: float) -> np.ndarray:
    return np.where(cd < limit, 0.0, np.where(cd < 1.0, (3.55 - 2.30) * 6670.05, (3.55 - 1.50) * 6670.05))


def make_vectors(grid: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        key: grid[key].to_numpy(float)
        for key in ("soil0", "rice0", "atmosphere", "irrigation", "fertilizer", "manure")
    }


def prepare_draws(draw_frame: pd.DataFrame, grid: pd.DataFrame, cfg: dict[str, float]) -> dict[str, np.ndarray]:
    draws = {
        "single_yield_kg_ha": draw_frame["single_yield_kg_ha"].to_numpy(float),
        "annual_yield_kg_ha": draw_frame["annual_double_rice_yield_kg_ha"].to_numpy(float),
        "exposure_single_days": draw_frame["exposure_single_days"].to_numpy(float),
        "exposure_first_days": draw_frame["exposure_first_days"].to_numpy(float),
        "exposure_second_days": draw_frame["exposure_second_days"].to_numpy(float),
        "f_int": draw_frame["f_int"].to_numpy(float),
        "f_lg": draw_frame["f_lg"].to_numpy(float),
        "leach_domain_mean": draw_frame["leach_domain_mean_g_ha_yr"].to_numpy(float),
        "runoff_domain_mean": draw_frame["runoff_domain_mean_g_ha_yr"].to_numpy(float),
        "rho_bulk": draw_frame["bulk_density_g_cm3"].to_numpy(float) * 1000.0,
        "mixing_depth": draw_frame["tillage_depth_cm"].to_numpy(float) / 100.0,
        "leach_relative": grid["leach_relative"].to_numpy(float),
        "runoff_relative": grid["runoff_relative"].to_numpy(float),
    }
    ph = grid["ph"].to_numpy(float)
    draws["beta"] = (
        draw_frame["beta_logcd"].to_numpy(float)[:, None]
        + draw_frame["beta_interaction"].to_numpy(float)[:, None]
        * (ph[None, :] - float(cfg["ph_median"]))
    )
    return draws


def build_level2(zone: np.ndarray, signature: np.ndarray, transition: np.ndarray,
                 atmosphere: np.ndarray, irrigation: np.ndarray) -> np.ndarray:
    input_type = np.where(atmosphere >= irrigation, 1, 2).astype(np.uint8)
    soil_acidity = np.isin(signature, [2, 3, 4])
    level2 = np.zeros(len(zone), dtype=np.uint8)
    level2[(zone == 1) & (signature == 1)] = 1
    level2[(zone == 1) & (signature != 1)] = 2
    level2[(zone == 2) & ~transition & (input_type == 1)] = 3
    level2[(zone == 2) & ~transition & (input_type == 2)] = 4
    level2[(zone == 2) & transition] = 5
    level2[(zone == 3) & soil_acidity] = 6
    level2[(zone == 3) & ~soil_acidity] = 7
    level2[(zone == 4) & ~transition & soil_acidity & (input_type == 1)] = 8
    level2[(zone == 4) & ~transition & soil_acidity & (input_type == 2)] = 9
    level2[(zone == 4) & ~transition & ~soil_acidity & (input_type == 1)] = 10
    level2[(zone == 4) & ~transition & ~soil_acidity & (input_type == 2)] = 11
    level2[(zone == 4) & transition] = 12
    if np.any(level2 == 0):
        raise ValueError(f"Unassigned response units: {int(np.sum(level2 == 0))}")
    return level2


def action_name(value: int) -> str:
    names = [(V, "V"), (WM, "WM"), (AF, "AF"), (FS, "FS")]
    return "+".join(name for bit, name in names if value & bit) or "Monitor"


def make_actions(zone: np.ndarray, unit: np.ndarray, soil0: np.ndarray,
                 screen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(zone)
    current = np.isin(zone, [3, 4])
    compound = zone == 4
    ep = (zone == 2) & (soil0 <= screen)
    soilhigh = soil0 > screen
    a0 = np.zeros(n, dtype=np.uint8)
    a1 = np.zeros(n, dtype=np.uint8)
    a1[(~current) & soilhigh] = V | AF
    a1[current & ~soilhigh] = V | FS
    a1[current & soilhigh] = V | AF | FS
    forbid = np.isin(unit, [3, 8, 10])
    a1[forbid] &= np.uint8(255 - FS)
    a2 = a1.copy()
    a2[compound] = V | WM | AF | FS
    a2[forbid] &= np.uint8(255 - FS)
    a3 = a2.copy()
    a3[ep] = V | WM
    return a0, a1, a2, a3, ep


def record_check(checks: dict[str, Any], name: str, actual: Any, expected: Any,
                 atol: float, rtol: float = 0.0, exact: bool = False) -> None:
    left = np.asarray(actual)
    right = np.asarray(expected)
    if left.shape != right.shape:
        checks[name] = {
            "pass": False, "shape_actual": list(left.shape),
            "shape_expected": list(right.shape), "max_abs_error": None,
            "mismatch_count": None, "atol": atol, "rtol": rtol,
        }
        return
    if left.dtype.kind in "OUS" or right.dtype.kind in "OUS":
        equal = left == right
        max_error = None
    else:
        lf = left.astype(float)
        rf = right.astype(float)
        finite = np.isfinite(lf) & np.isfinite(rf)
        diff = np.abs(lf - rf)
        max_error = float(np.nanmax(diff)) if diff.size else 0.0
        equal = np.isclose(lf, rf, atol=atol, rtol=rtol, equal_nan=True)
        equal &= finite | (np.isnan(lf) & np.isnan(rf))
    if exact:
        equal = left == right
    checks[name] = {
        "pass": bool(np.all(equal)),
        "max_abs_error": max_error,
        "mismatch_count": int(np.size(equal) - np.count_nonzero(equal)),
        "atol": atol, "rtol": rtol,
    }


def baseline_rows(sim10: dict[str, np.ndarray], rice0: np.ndarray, soil0: np.ndarray,
                  area: float, limit: float) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    crop10 = sim10["crop_draws"]
    metrics = {
        "soil_delta10": (sim10["soil_draws"].astype(float) - soil0[None, :]).mean(axis=1),
        "new_area_y10": np.sum((rice0[None, :] < limit) & (crop10 >= limit), axis=1) * area,
        "total_exceedance_y10": np.sum(crop10 >= limit, axis=1) * area,
    }
    rows = [{"metric": key, **quantiles(value)} for key, value in metrics.items()]
    return pd.DataFrame(rows), {key: quantiles(value) for key, value in metrics.items()}


def untreated_unit_rows(
    unit: np.ndarray, pmax: np.ndarray, entropy: np.ndarray, stability: np.ndarray,
    transition_draws: np.ndarray, sim10: dict[str, np.ndarray], rice0: np.ndarray,
    soil0: np.ndarray, area: float, limit: float,
    vectors: dict[str, np.ndarray], draws: dict[str, np.ndarray], years: int,
) -> list[dict[str, Any]]:
    """Summarize untreated ten-year burden/change for every response unit."""
    crop10 = sim10["crop_draws"]
    soil10 = sim10["soil_draws"]
    rows: list[dict[str, Any]] = []
    masks = [np.ones(len(unit), dtype=bool)] + [unit == j for j in range(1, 13)]
    # Burden and exceedance intensity integrate all ten representative harvests.
    # Year-10 concentrations alone cannot substitute for these time means.
    concentration_sum = np.zeros((len(masks), crop10.shape[0]), dtype=float)
    excess_sum = np.zeros_like(concentration_sum)
    for year in range(1, years + 1):
        annual_crop = simulate_condelastic(vectors, draws, year, keep_crop=True)["crop_draws"].astype(float)
        annual_excess = np.maximum(annual_crop - limit, 0.0)
        for code, mask in enumerate(masks):
            if mask.any():
                concentration_sum[code] += annual_crop[:, mask].mean(axis=1)
                excess_sum[code] += annual_excess[:, mask].mean(axis=1)
    for code, mask in enumerate(masks):
        row: dict[str, Any] = {
            "source": "untreated", "version": "untreated", "scenario": "baseline",
            "unit": UNIT_NAMES[code], "cells": int(mask.sum()),
            "area_ha": float(mask.sum() * area),
            "area_percent": float(100.0 * mask.mean()),
            "mean_p_max": float(np.mean(pmax[mask])) if mask.any() else np.nan,
            "mean_entropy_norm": float(np.mean(entropy[mask])) if mask.any() else np.nan,
            "stable_percent_within_unit": float(100.0 * np.mean(stability[mask] == 1)) if mask.any() else np.nan,
            "ten_year_transition_probability_mean": float(np.mean(transition_draws[:, mask])) if mask.any() else np.nan,
        }
        if mask.any():
            soil_delta = (soil10[:, mask].astype(float) - soil0[mask]).mean(axis=1)
            grain = crop10[:, mask].astype(float).mean(axis=1)
            grain_delta = grain - rice0[mask].mean()
            excess = np.maximum(crop10[:, mask].astype(float) - limit, 0.0).mean(axis=1)
            exceed = np.sum(crop10[:, mask] >= limit, axis=1) * area
            new = np.sum((rice0[mask][None, :] < limit) & (crop10[:, mask] >= limit), axis=1) * area
            add_fields(row, "soil_delta10", soil_delta)
            add_fields(row, "grain_y10", grain)
            add_fields(row, "grain_delta10", grain_delta)
            add_fields(row, "time_mean_grain", concentration_sum[code] / years)
            add_fields(row, "B10", concentration_sum[code] / years / limit)
            add_fields(row, "E10", excess_sum[code] / years / limit)
            add_fields(row, "exceed_y10", exceed)
            add_fields(row, "new_y10", new)
        rows.append(row)
    return rows


def run_governance(
    version: str, actions: list[np.ndarray], source_masks: list[np.ndarray], ep: np.ndarray,
    vectors: dict[str, np.ndarray], draws: dict[str, np.ndarray], zone: np.ndarray,
    unit: np.ndarray, soil0: np.ndarray, rice0: np.ndarray, screen: np.ndarray,
    area: float, limit: float, years: int, case: str, reduction: float,
    all_inputs: bool, cell_rows: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, int], dict[str, np.ndarray]]]:
    n = len(soil0)
    n_draws = len(draws["f_int"])
    discount = np.power(1.03, -np.arange(years))
    dominant = np.argmax(np.stack([vectors[k] for k in ("atmosphere", "irrigation", "fertilizer", "manure")]), axis=0)
    summary: list[dict[str, Any]] = []
    annual: list[dict[str, Any]] = []
    attribution: list[dict[str, Any]] = []
    units_out: list[dict[str, Any]] = []
    stored: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    unit_masks = [np.ones(n, dtype=bool)] + [unit == j for j in range(1, 13)]

    def process(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        state0 = simulate_condelastic(
            vectors, draws, 0,
            scale_atm=scales[0], scale_irr=scales[1],
            scale_fert=scales[2], scale_manure=scales[3], keep_crop=True,
        )
        delta = state0["delta_draws"].astype(float)
        leaf0 = np.minimum(
            vectors["atmosphere"][None, :]
            * (draws["exposure_single_days"][:, None] / DAYS_PER_YEAR)
            * draws["f_int"][:, None] * draws["f_lg"][:, None] * 1000.0
            / draws["single_yield_kg_ha"][:, None],
            rice0[None, :],
        )
        root0 = np.maximum(rice0[None, :] - leaf0, 0.0)
        return delta, root0, leaf0 * scales[0][None, :]

    for si, acts in enumerate(actions):
        source_mask = source_masks[si]
        scales = np.ones((4, n), dtype=float)
        if si >= 2:
            if all_inputs:
                scales[:, source_mask] = 1.0 - reduction
            else:
                for k in range(4):
                    scales[k, source_mask & (dominant == k)] = 1.0 - reduction
        delta, root0, leaf = process(scales)
        planned = plan_cost(acts, discount)
        pf = factor(acts)
        cost_state = np.zeros((n_draws, n), dtype=np.float32)
        means = np.zeros((n_draws, years), dtype=float)
        excess = np.zeros_like(means)
        exceed = np.zeros_like(means)
        new = np.zeros_like(means)
        soil_change = np.zeros_like(means)
        soil_area = np.zeros_like(means)
        rem = np.zeros_like(means)
        down = np.zeros_like(means)
        groups = {
            "EP_all": ep,
            "EP_compliant": ep & (rice0 < limit),
            "EP_exceeding": ep & (rice0 >= limit),
        }
        group_data = {
            key: {name: np.zeros(n_draws) for name in ("rem", "down", "cum_exceed", "cum_new", "sum_c", "sum_e")}
            for key in groups
        }
        for group, mask in groups.items():
            group_data[group]["_mask"] = mask
            group_data[group]["_cells"] = int(mask.sum())
        unit_c = np.zeros((13, n_draws), dtype=float)
        unit_e = np.zeros_like(unit_c)
        final_soil = np.zeros_like(unit_c)
        final_grain = np.zeros_like(unit_c)
        first = np.zeros((n_draws, int(groups["EP_compliant"].sum())), dtype=np.uint8)

        for yi in range(years):
            soil = np.maximum(soil0[None, :] + (yi + 1) * delta, 0.0)
            raw = np.maximum(
                (root0 + DELTA_DEFAULT)
                * np.power((soil + DELTA_DEFAULT) / (soil0[None, :] + DELTA_DEFAULT), draws["beta"])
                - DELTA_DEFAULT,
                0.0,
            ) + leaf
            real = np.maximum(0.0, raw * pf[None, :] - rescue(cost_state))
            above = real >= limit
            new_cells = above & (rice0[None, :] < limit)
            positive = np.maximum(real - limit, 0.0)
            means[:, yi] = real.mean(axis=1)
            excess[:, yi] = positive.mean(axis=1)
            exceed[:, yi] = above.sum(axis=1) * area
            new[:, yi] = new_cells.sum(axis=1) * area
            soil_change[:, yi] = (soil - soil0).mean(axis=1)
            soil_area[:, yi] = (soil > screen[None, :]).sum(axis=1) * area

            down_cell = loss(real, limit) * area * discount[yi] / FX
            requested = tier(real, limit).astype(np.float32)
            increment = np.maximum(requested - cost_state, 0.0)
            rem_cell = increment * area * discount[yi] / FX
            down[:, yi] = down_cell.sum(axis=1)
            rem[:, yi] = rem_cell.sum(axis=1)
            for group, mask in groups.items():
                data = group_data[group]
                data["rem"] += rem_cell[:, mask].sum(axis=1)
                data["down"] += down_cell[:, mask].sum(axis=1)
                data["cum_exceed"] += above[:, mask].sum(axis=1) * area
                data["cum_new"] += new_cells[:, mask].sum(axis=1) * area
                if mask.any():
                    data["sum_c"] += real[:, mask].mean(axis=1)
                    data["sum_e"] += positive[:, mask].mean(axis=1)
            compliant_above = above[:, groups["EP_compliant"]]
            first[(first == 0) & compliant_above] = yi + 1
            if case == "dominant_100":
                for j, mask in enumerate(unit_masks):
                    unit_c[j] += real[:, mask].mean(axis=1)
                    unit_e[j] += positive[:, mask].mean(axis=1)
                    if yi == years - 1:
                        final_soil[j] = (soil[:, mask] - soil0[mask]).mean(axis=1)
                        final_grain[j] = (real[:, mask] - rice0[mask]).mean(axis=1)
            cost_state = np.maximum(cost_state, requested)
            if yi == years - 1:
                grain_median = np.median(real, axis=0)
                soil_median = np.median(soil, axis=0)

        results = {
            "exceed_y10": exceed[:, -1], "new_y10": new[:, -1],
            "soil_delta10": soil_change[:, -1],
            "soil_above_screen_y10": soil_area[:, -1],
            "cum_exceed": exceed.sum(axis=1), "cum_new": new.sum(axis=1),
            "B10": means.mean(axis=1) / limit, "E10": excess.mean(axis=1) / limit,
            "mean_grain_y10": means[:, -1],
            "grain_delta10": means[:, -1] - rice0.mean(),
            "planned_cost_usd": np.full(n_draws, planned.sum() * area),
            "rem_cost_usd": rem.sum(axis=1), "downgrade_cost_usd": down.sum(axis=1),
        }
        results["known_cost_usd"] = results["planned_cost_usd"] + results["rem_cost_usd"] + results["downgrade_cost_usd"]
        results["source_area_ha"] = np.asarray(float(source_mask.sum() * area))
        row: dict[str, Any] = {"version": version, "case": case, "scenario": f"T{si}", "source_reduction_fraction": reduction}
        for key, values in results.items():
            if isinstance(values, np.ndarray) and values.ndim == 1 and len(values) == n_draws:
                add_fields(row, key, values)
            else:
                row[key] = float(values)
        summary.append(row)

        for yi in range(years):
            annual_row: dict[str, Any] = {"version": version, "case": case, "scenario": f"T{si}", "year": yi + 1}
            for key, values in (
                ("exceed_area_ha", exceed), ("new_area_ha", new),
                ("soil_delta", soil_change), ("mean_grain", means),
                ("rem_cost_usd", rem), ("downgrade_cost_usd", down),
            ):
                add_fields(annual_row, key, values[:, yi])
            annual.append(annual_row)

        for group, mask in groups.items():
            data = group_data[group]
            data["planned_cost_usd"] = np.full(n_draws, planned[mask].sum() * area)
            data["known_cost_usd"] = data["planned_cost_usd"] + data["rem"] + data["down"]
            data["B10"] = data["sum_c"] / years / limit
            data["E10"] = data["sum_e"] / years / limit
            attr_row: dict[str, Any] = {
                "version": version, "case": case, "scenario": f"T{si}",
                "subset": group, "cells": int(mask.sum()), "area_ha": float(mask.sum() * area),
            }
            for key in ("known_cost_usd", "planned_cost_usd", "cum_exceed", "cum_new", "B10", "E10"):
                add_fields(attr_row, key, data[key])
            attribution.append(attr_row)

        if case == "dominant_100":
            for j in range(13):
                unit_row: dict[str, Any] = {
                    "version": version, "scenario": f"T{si}",
                    "unit": UNIT_NAMES[j], "cells": int(unit_masks[j].sum()),
                }
                for key, values in (
                    ("B10", unit_c[j] / years / limit),
                    ("E10", unit_e[j] / years / limit),
                    ("soil_delta10", final_soil[j]),
                    ("grain_delta10", final_grain[j]),
                ):
                    add_fields(unit_row, key, values)
                units_out.append(unit_row)
            cell_rows[f"{version}_{case}_T{si}"] = pd.DataFrame({
                "cell": np.arange(n), "grain_y10_median": grain_median,
                "soil_y10_median": soil_median,
            })
        # Keep draw-level subset arrays for the exact EP extension
        # decomposition in paired_comparisons.csv.  Underscored entries are
        # internal and are never serialized as scenario metrics.
        results["_groups"] = group_data
        stored[(case, si)] = results
    return summary, annual, attribution, units_out, stored


def paired_rows(version: str, case: str, scenario_results: dict[tuple[str, int], dict[str, np.ndarray]],
                actions: list[np.ndarray], source_masks: list[np.ndarray], area: float,
                annuity: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Headline source-control comparison: T2 extends T1 with WM plus source
    # control on the Compound mask.  Keep it draw-paired with the same metric
    # columns as the T3 comparisons.
    r1 = scenario_results[(case, 1)]
    r2 = scenario_results[(case, 2)]
    row: dict[str, Any] = {"version": version, "case": case, "comparison": "T2_vs_T1"}
    for key in ("soil_delta10", "exceed_y10", "cum_exceed", "B10", "E10"):
        avoided = r1[key] - r2[key]
        reduction = np.divide(
            (r1[key] - r2[key]) * 100.0, r1[key],
            out=np.full_like(r1[key], np.nan, dtype=float), where=r1[key] != 0,
        )
        add_fields(row, f"{key}_avoided", avoided)
        add_fields(row, f"{key}_reduction_pct", reduction)
    source_area = r2["source_area_ha"] - r1["source_area_ha"]
    add_fields(row, "saving_usd", r1["known_cost_usd"] - r2["known_cost_usd"])
    add_fields(
        row, "additional_SC_break_even_usd_ha_yr",
        (r1["known_cost_usd"] - r2["known_cost_usd"]) / (source_area * annuity)
        if source_area > 0 else np.full_like(r1["known_cost_usd"], np.nan),
    )
    rows.append(row)

    r3 = scenario_results[(case, 3)]
    for comp in (0, 1, 2):
        rc = scenario_results[(case, comp)]
        row: dict[str, Any] = {"version": version, "case": case, "comparison": f"T3_vs_T{comp}"}
        for key in ("soil_delta10", "exceed_y10", "cum_exceed", "B10", "E10"):
            avoided = rc[key] - r3[key]
            denominator = rc[key]
            reduction = np.divide(
                (denominator - r3[key]) * 100.0, denominator,
                out=np.full_like(denominator, np.nan, dtype=float), where=denominator != 0,
            )
            add_fields(row, f"{key}_avoided", avoided)
            add_fields(row, f"{key}_reduction_pct", reduction)
        add_fields(row, "saving_usd", rc["known_cost_usd"] - r3["known_cost_usd"])
        additional_area = r3["source_area_ha"] - rc["source_area_ha"]
        add_fields(row, "additional_SC_break_even_usd_ha_yr", (rc["known_cost_usd"] - r3["known_cost_usd"]) / (additional_area * annuity) if additional_area > 0 else np.full_like(rc["known_cost_usd"], np.nan))
        rows.append(row)

    # Exact decomposition of the T3 extension benefits within EP.  The
    # governance run retains the three subset draw arrays so this remains a
    # paired calculation rather than a subtraction of independently
    # summarized quantiles.
    g2 = scenario_results[(case, 2)]["_groups"]
    g3 = scenario_results[(case, 3)]["_groups"]
    total = g2["EP_all"]["known_cost_usd"] - g3["EP_all"]["known_cost_usd"]
    subset_sum = (
        g2["EP_compliant"]["known_cost_usd"] - g3["EP_compliant"]["known_cost_usd"]
        + g2["EP_exceeding"]["known_cost_usd"] - g3["EP_exceeding"]["known_cost_usd"]
    )
    if not np.allclose(total, subset_sum, atol=1e-6, rtol=0.0):
        raise ValueError(f"{version}_{case} EP cost closure failed")
    if not np.allclose(
        scenario_results[(case, 2)]["known_cost_usd"] - scenario_results[(case, 3)]["known_cost_usd"],
        total, atol=1e-5, rtol=0.0,
    ):
        raise ValueError(f"{version}_{case} regional extension cost closure failed")
    for group in ("EP_all", "EP_compliant", "EP_exceeding"):
        saving = g2[group]["known_cost_usd"] - g3[group]["known_cost_usd"]
        cells = int(g2[group]["_cells"])
        group_area = cells * area
        row = {
            "version": version, "case": case, "comparison": "T3_vs_T2",
            "subset": group, "area_ha": float(group_area),
        }
        add_fields(row, "saving_usd", saving)
        add_fields(row, "avoided_cum_new_ha_yr", g2[group]["cum_new"] - g3[group]["cum_new"])
        add_fields(row, "additional_SC_break_even_usd_ha_yr", saving / (group_area * annuity))
        add_fields(
            row, "total_field_SC_budget_usd_ha_yr",
            (g2[group]["rem"] + g2[group]["down"] - g3[group]["rem"] - g3[group]["down"])
            / (group_area * annuity),
        )
        rows.append(row)
    return rows


def compare_scenario_reference(output: pd.DataFrame, reference: pd.DataFrame | None,
                               checks: dict[str, Any]) -> None:
    if reference is None:
        checks["ScenarioReference"] = {"pass": True, "skipped": True, "reason": "sheet absent"}
        return
    required = {"version", "case", "scenario"}
    if not required.issubset(reference.columns):
        checks["ScenarioReference"] = {"pass": False, "skipped": False, "reason": "missing version/case/scenario columns"}
        return
    ref = reference[(reference["version"].astype(str) == "current_modal_noFS") & (reference["case"].astype(str) == "dominant_100")].copy()
    actual = output[(output["version"].astype(str) == "current_modal_noFS") & (output["case"].astype(str) == "dominant_100")].copy()
    numeric = [c for c in actual.columns if c in ref.columns and c not in {"version", "case", "scenario"}]
    diffs: list[float] = []
    mismatch = 0
    for scenario in sorted(set(actual["scenario"].astype(str))):
        a = actual[actual["scenario"].astype(str) == scenario].iloc[0]
        r = ref[ref["scenario"].astype(str) == scenario]
        if r.empty:
            mismatch += len(numeric)
            continue
        r = r.iloc[0]
        for column in numeric:
            av = pd.to_numeric(pd.Series([a[column]]), errors="coerce").iloc[0]
            rv = pd.to_numeric(pd.Series([r[column]]), errors="coerce").iloc[0]
            if pd.isna(av) and pd.isna(rv):
                continue
            if pd.isna(av) or pd.isna(rv):
                mismatch += 1
                continue
            diff = abs(float(av) - float(rv))
            diffs.append(diff)
            if not np.isclose(float(av), float(rv), atol=5e-5, rtol=1e-8):
                mismatch += 1
    checks["ScenarioReference"] = {
        "pass": mismatch == 0 and bool(len(ref) >= len(actual)),
        "skipped": False, "max_abs_error": float(max(diffs)) if diffs else None,
        "mismatch_count": int(mismatch), "atol": 5e-5, "rtol": 1e-8,
        "reference_rows": int(len(ref)), "actual_rows": int(len(actual)),
    }


def main() -> int:
    global LIMIT_DEFAULT, DELTA_DEFAULT
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=here / "CA_DRZ_data.xlsx")
    parser.add_argument("--out", type=Path, default=here / "results")
    parser.add_argument("--sensitivities", action="store_true", help="also run dominant_50, dominant_75 and all_inputs_100")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    grid, rules, draw_frame, cfg, scenario_reference = load_inputs(args.data)
    n_draws = int(round(cfg["draws"]))
    years = int(round(cfg["years"]))
    limit = float(cfg.get("grain_limit", LIMIT_DEFAULT))
    delta_constant = float(cfg["delta"])
    area = float(cfg["cell_area_ha"])
    if n_draws != N_DRAWS_DEFAULT:
        raise ValueError("This frozen package requires exactly 500 accepted process/bootstrap draws")
    if years != T_DEFAULT:
        raise ValueError("This frozen package requires years=10")
    LIMIT_DEFAULT = limit
    DELTA_DEFAULT = delta_constant

    vectors = make_vectors(grid)
    tree = infer_frozen_tree(grid, rules)
    bootstrap = parse_bootstrap_bits(grid, n_draws)
    draws = prepare_draws(draw_frame, grid, cfg)

    # The simulator is called separately for 0, 1 and 10 years to retain the
    # native float32 hand-off and to avoid copying a precomputed future table.
    baseline0 = simulate_condelastic(vectors, draws, 0, keep_crop=True)
    baseline1 = simulate_condelastic(vectors, draws, 1, keep_crop=True)
    baseline10 = simulate_condelastic(vectors, draws, 10, keep_crop=True)
    baseline_frame, baseline_metrics = baseline_rows(baseline10, vectors["rice0"], vectors["soil0"], area, limit)

    potential_high = None
    s = tree["screen"]
    k = control_threshold(grid["ph"].to_numpy(float))
    soil0 = vectors["soil0"]
    rice0 = vectors["rice0"]
    delta = baseline1["delta_draws"]
    soil1 = baseline1["soil_draws"]
    soil10 = baseline10["soil_draws"]
    crop10 = baseline10["crop_draws"]
    below = soil0 < s
    between = (soil0 >= s) & (soil0 < k)
    over = soil0 >= k
    transition_draws = (rice0[None, :] < limit) & (crop10 >= limit)
    fast = below[None, :] & (soil10 >= s[None, :])
    upgrade = between[None, :] & (delta >= 0.01)
    high_acc = over[None, :] & (delta >= 0.01)
    potential_high = fast | upgrade | high_acc | transition_draws
    masks = np.stack([
        (~bootstrap) & (~potential_high), (~bootstrap) & potential_high,
        bootstrap & (~potential_high), bootstrap & potential_high,
    ])
    probs = masks.mean(axis=1).astype(np.float32)
    zone = (np.argmax(probs, axis=0) + 1).astype(np.uint8)
    pmax = np.max(probs, axis=0)
    ordered = np.sort(probs, axis=0)
    margin = ordered[-1] - ordered[-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.sum(np.where(probs > 0, probs * np.log(probs), 0.0), axis=0) / np.log(4.0)
    stability = np.where(pmax >= 0.80, 1, np.where(pmax >= 0.50, 2, 3)).astype(np.uint8)
    med_crop10 = np.median(crop10, axis=0)
    det_transition = (rice0 < limit) & (med_crop10 >= limit)
    det_potential = (
        ((soil0 < s) & (np.median(soil10, axis=0) >= s))
        | (((soil0 >= s) & (soil0 < k)) & (np.median(delta, axis=0) >= 0.01))
        | ((soil0 >= k) & (np.median(delta, axis=0) >= 0.01))
        | det_transition
    )
    det_zone = np.where(~tree["current_high"] & ~det_potential, 1, np.where(~tree["current_high"] & det_potential, 2, np.where(tree["current_high"] & ~det_potential, 3, 4))).astype(np.uint8)
    unit = build_level2(zone, tree["signature"], det_transition, vectors["atmosphere"], vectors["irrigation"])
    a0, a1, a2, a3, ep = make_actions(zone, unit, soil0, s)
    actions = [a0, a1, a2, a3]
    source_masks = [np.zeros(len(grid), dtype=bool), np.zeros(len(grid), dtype=bool), zone == 4, (zone == 4) | ep]

    cell_output = grid[["cell_index", "row", "column", "lon", "lat", "x", "y", "soil0", "rice0", "ph", "som", "atmosphere", "irrigation", "fertilizer", "manure"]].copy()
    cell_output["current_prob"] = tree["probability"]
    cell_output["current_signature"] = tree["signature"]
    cell_output["current_high"] = tree["current_high"]
    cell_output["zone"] = zone
    cell_output["unit"] = unit
    cell_output["pmax"] = pmax
    cell_output["margin"] = margin
    cell_output["entropy_norm"] = entropy
    cell_output["stability"] = stability
    cell_output["potential_probability"] = potential_high.mean(axis=0)
    cell_output["det_transition"] = det_transition
    cell_output["EP_current"] = ep
    cell_output["dominant_source"] = np.argmax(np.stack([vectors[k] for k in ("atmosphere", "irrigation", "fertilizer", "manure")]), axis=0)
    for i, values in enumerate(actions):
        cell_output[f"T{i}_action"] = values
        cell_output[f"T{i}_package"] = [action_name(int(value)) for value in values]
    cell_output.to_csv(args.out / "cell_zoning.csv", index=False, encoding="utf-8-sig")

    baseline_frame.to_csv(args.out / "baseline_summary.csv", index=False, encoding="utf-8-sig")
    unit_summary: list[dict[str, Any]] = untreated_unit_rows(
        unit, pmax, entropy, stability, transition_draws, baseline10,
        rice0, soil0, area, limit, vectors, draws, years,
    )
    cell_year10: dict[str, pd.DataFrame] = {}
    summary, annual, attribution, unit_rows, central_results = run_governance(
        "current_modal_noFS", actions, source_masks, ep, vectors, draws, zone, unit,
        soil0, rice0, s, area, limit, years, "dominant_100", 1.0, False, cell_year10,
    )
    unit_summary.extend(unit_rows)
    scenario_results: dict[tuple[str, int], dict[str, np.ndarray]] = central_results
    cases = [("dominant_100", 1.0, False)]
    if args.sensitivities:
        cases.extend([("dominant_50", 0.5, False), ("dominant_75", 0.75, False), ("all_inputs_100", 1.0, True)])
    for case, reduction, all_inputs in cases[1:]:
        # T0/T1 are identical across source-control sensitivity cases and are
        # reused only for paired calculations, as in the owning governance
        # run; they are not duplicated in the public summary tables.
        scenario_results[(case, 0)] = scenario_results[("dominant_100", 0)]
        scenario_results[(case, 1)] = scenario_results[("dominant_100", 1)]
        add_summary, add_annual, add_attr, _, add_results = run_governance(
            "current_modal_noFS", actions, source_masks, ep, vectors, draws, zone, unit,
            soil0, rice0, s, area, limit, years, case, reduction, all_inputs, cell_year10,
        )
        summary.extend([row for row in add_summary if row["scenario"] in {"T2", "T3"}])
        annual.extend([row for row in add_annual if row["scenario"] in {"T2", "T3"}])
        attribution.extend([row for row in add_attr if row["scenario"] in {"T2", "T3"}])
        scenario_results.update({key: value for key, value in add_results.items() if key[1] >= 2})

    # Paired comparisons are emitted for the central run; sensitivity paired
    # rows are added when requested using their own draw-level results.
    discount = np.power(1.03, -np.arange(years))
    annuity = discount.sum()
    pairs: list[dict[str, Any]] = []
    for case, _, _ in cases:
        case_results = {key: value for key, value in scenario_results.items() if key[0] == case}
        pairs.extend(paired_rows("current_modal_noFS", case, case_results, actions, source_masks, area, annuity))

    # The public unit summary is the central governance branch, matching the
    # owning run's dominant_100 unit table.
    pd.DataFrame(unit_summary).to_csv(args.out / "unit_summary.csv", index=False, encoding="utf-8-sig")
    scenario_frame = pd.DataFrame(summary)
    scenario_frame.to_csv(args.out / "scenario_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(args.out / "paired_comparisons.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(attribution).to_csv(args.out / "EP_attribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(args.out / "annual_trajectories.csv", index=False, encoding="utf-8-sig")

    checks: dict[str, Any] = {}
    record_check(checks, "current_probability", tree["probability"], grid["current_prob_ref"].to_numpy(float), 1e-6)
    record_check(checks, "current_signature", tree["signature"], grid["current_signature_ref"].to_numpy(np.uint8), 0.0, exact=True)
    record_check(checks, "current_high", tree["current_high"], grid["current_high_ref"].to_numpy(bool), 0.0, exact=True)
    record_check(checks, "zone", zone, grid["zone_ref"].to_numpy(np.uint8), 0.0, exact=True)
    record_check(checks, "unit", unit, grid["unit_ref"].to_numpy(np.uint8), 0.0, exact=True)
    record_check(checks, "pmax", pmax, grid["pmax_ref"].to_numpy(float), 1e-6)
    record_check(checks, "baseline_soil_delta10_median", np.asarray(baseline_metrics["soil_delta10"]["median"]), np.asarray(0.39145778917817614), 5e-6)
    record_check(checks, "baseline_new_area_y10_median", np.asarray(baseline_metrics["new_area_y10"]["median"]), np.asarray(445.09664467448505), 5e-6)
    record_check(checks, "baseline_total_exceedance_y10_median", np.asarray(baseline_metrics["total_exceedance_y10"]["median"]), np.asarray(39898.30283343357), 5e-6)
    compare_scenario_reference(scenario_frame, scenario_reference, checks)

    verification = {
        "status": "pass" if all(item.get("pass", False) for item in checks.values()) else "fail",
        "input": str(args.data), "output": str(args.out), "cells": int(len(grid)),
        "draws": n_draws, "years": years, "checks": checks,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "openpyxl": openpyxl.__version__,
        },
        "notes": [
            "Frozen CART rules were evaluated on float32 grid predictors.",
            "Bootstrap states were read as 500-character strings and paired in accepted-draw order.",
        ],
    }
    (args.out / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": verification["status"], "cells": len(grid), "out": str(args.out)}, ensure_ascii=False))
    return 0 if verification["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
