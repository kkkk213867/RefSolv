"""Recompute endpoint-scoped MNSol metrics and paired solute bootstrap."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(HERE))
from anchor_baselines import load_frame  # noqa: E402
from core_features import SOURCE_SHA256, regression_metrics, sha256  # noqa: E402

SEEDS = [47, 71, 97, 113, 131]
METHODS = ["direct_condition", "anchordelta", "solvmate_adapted", "analytic_transport"]
source = PUBLIC / "data/raw/mnsol.csv"
assert sha256(source) == SOURCE_SHA256
frame, _, _ = load_frame(source)
assert len(frame) == 2486
assert frame["is_relative"].value_counts().to_dict() == {0.0: 2369, 1.0: 117}
registry = pd.read_csv(PUBLIC / "splits/mnsol_endpoint_registry.csv").set_index("row_index")
assert np.array_equal(frame["is_relative"].to_numpy(dtype=int), registry["endpoint_flag"].to_numpy(dtype=int))
frame["solute"] = registry["solute_cluster"].to_numpy()


def load_predictions(seed, strict):
    if strict:
        path = PUBLIC / "results/predictions/endpoint_matched_mnsol" / f"endpoint_abs_seed{seed}_20261209/predictions.csv.gz"
    else:
        path = PUBLIC / "results/predictions/same_information_controls/mnsol" / f"mnsol_seed{seed}_sameinfo_v1/predictions.csv.gz"
    pred = pd.read_csv(path)
    assert not {"target", "solute", "solvent"} & set(pred.columns)
    pred = pred.merge(frame[["target", "solute", "is_relative"]].rename_axis("row_index").reset_index(),
                      on="row_index", how="left", validate="one_to_one")
    for method in METHODS:
        assert pred[f"{method}_eligible"].notna().all()
    assert len(pred) == len(set(pred.row_index))
    pred["split"] = seed
    pred["protocol"] = "strict_absolute" if strict else "original_mixed"
    if strict:
        assert pred.is_relative.eq(0).all()
    return pred


all_original = pd.concat([load_predictions(seed, False) for seed in SEEDS], ignore_index=True)
all_strict = pd.concat([load_predictions(seed, True) for seed in SEEDS], ignore_index=True)
assert all_original.groupby("split").size().to_dict() == {47: 100, 71: 188, 97: 166, 113: 198, 131: 238}
assert all_strict.groupby("split").size().to_dict() == {47: 93, 71: 188, 97: 166, 113: 193, 131: 238}

original_abs = all_original.loc[all_original.is_relative.eq(0)].copy()
original_rel = all_original.loc[all_original.is_relative.eq(1)].copy()
assert original_abs.groupby("split").size().equals(all_strict.groupby("split").size())
assert np.array_equal(original_abs[["split", "row_index"]].to_numpy(),
                      all_strict[["split", "row_index"]].to_numpy())

rows = []
for label, cohort in [("original_all", all_original), ("original_absolute_queries", original_abs),
                      ("strict_absolute", all_strict), ("original_relative_queries", original_rel)]:
    for seed, group in cohort.groupby("split", sort=True):
        eligible_mask = group["anchordelta_eligible"].to_numpy(dtype=bool)
        for method in METHODS:
            assert np.array_equal(eligible_mask, group[f"{method}_eligible"].to_numpy(dtype=bool))
        for method in METHODS:
            for scope, selection in [("assisted", eligible_mask), ("full", np.ones(len(group), dtype=bool))]:
                selected = group.loc[selection]
                result = regression_metrics(selected.target.to_numpy(), selected[method].to_numpy())
                rows.append({"protocol": label, "seed": seed, "method": method, "scope": scope,
                             "query_n": len(selected), "solute_n": selected.solute.nunique(),
                             "coverage": eligible_mask.mean(), "rmse": result["rmse"], "mae": result["mae"]})
metrics = pd.DataFrame(rows)
output_dir = PUBLIC / "runs/rebuilt_endpoint_results"
output_dir.mkdir(parents=True, exist_ok=True)
metrics.to_csv(output_dir / "per_split_metrics.csv", index=False)

def summarize(cohort_name):
    sub = metrics[(metrics.protocol == cohort_name) & (metrics.scope == "assisted")]
    output = {}
    for method in METHODS:
        m = sub[sub.method == method]
        output[method] = {"mean_rmse": float(m.rmse.mean()), "sd_rmse": float(m.rmse.std(ddof=1)),
                          "mean_mae": float(m.mae.mean()), "sd_mae": float(m.mae.std(ddof=1))}
    return {"methods": output,
            "ratio_of_split_mean_rmse_gain_percent": float(100 * (1 - output["anchordelta"]["mean_rmse"] / output["direct_condition"]["mean_rmse"]))}


def bootstrap(cohort, label, seed=20261209, draws=10000):
    subset = cohort.loc[cohort.anchordelta_eligible & cohort.direct_condition_eligible].copy()
    clusters = np.array(sorted(subset.solute.unique()))
    solute_ids = pd.Categorical(subset.solute, categories=clusters).codes
    split_ids = pd.Categorical(subset.split, categories=SEEDS).codes
    assert (solute_ids >= 0).all() and (split_ids >= 0).all()
    shape = (len(clusters), len(SEEDS))
    n = np.zeros(shape)
    direct = np.zeros(shape)
    delta = np.zeros(shape)
    for i in range(len(subset)):
        c, s = solute_ids[i], split_ids[i]
        n[c, s] += 1
        direct[c, s] += (subset.direct_condition.iat[i] - subset.target.iat[i]) ** 2
        delta[c, s] += (subset.anchordelta.iat[i] - subset.target.iat[i]) ** 2
    assert (n.sum(axis=0) > 0).all()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=draws)
    denominator = counts @ n
    if (denominator == 0).any():
        raise RuntimeError("empty split in a bootstrap draw")
    dr = np.sqrt((counts @ direct) / denominator).mean(axis=1)
    ar = np.sqrt((counts @ delta) / denominator).mean(axis=1)
    gain = 100 * (1 - ar / dr)
    per_seed = metrics[(metrics.protocol == label) & (metrics.scope == "assisted")]
    point_d = per_seed[per_seed.method == "direct_condition"].rmse.mean()
    point_a = per_seed[per_seed.method == "anchordelta"].rmse.mean()
    point = 100 * (1 - point_a / point_d)
    return {"sampling_unit": "solute identity, retained across all five partitions",
            "statistic": "100*(1-mean_split_RMSE_AnchorDelta/mean_split_RMSE_Direct)",
            "draws": draws, "rng_seed": seed, "solute_clusters": len(clusters),
            "split_query_observations": len(subset), "unique_split_query_rows": subset.row_index.nunique(),
            "point_gain_percent": float(point),
            "percentile_95_ci_percent": [float(x) for x in np.quantile(gain, [.025, .975])],
            "pr_gain_positive": float(np.mean(gain > 0)),
            "point_direct_mean_rmse": float(point_d), "point_delta_mean_rmse": float(point_a)}


out = {"source_rows": len(frame), "summary": {name: summarize(name) for name in
       ["original_all", "original_absolute_queries", "strict_absolute"]},
       "bootstraps": {"original_all": bootstrap(all_original, "original_all"),
                      "original_absolute_queries": bootstrap(original_abs, "original_absolute_queries"),
                      "strict_absolute": bootstrap(all_strict, "strict_absolute")},
       "relative_descriptive": {"full_test_rows": len(original_rel),
                                "assisted_rows": int(original_rel.anchordelta_eligible.sum()),
                                "split_distribution": original_rel.groupby("split").size().to_dict(),
                                "training_note": "original mixed-endpoint model; not a relative-only validation"}}
recorded = json.loads((PUBLIC / "results/tables/endpoint_matched_mnsol/analysis_results.json").read_text())
for cohort in ("original_all", "original_absolute_queries", "strict_absolute"):
    a = out["bootstraps"][cohort]
    b = recorded["bootstraps"][cohort]
    for field in ("point_gain_percent", "point_direct_mean_rmse", "point_delta_mean_rmse"):
        assert np.isclose(a[field], b[field], atol=1e-9, rtol=0), (cohort, field)
    assert np.allclose(a["percentile_95_ci_percent"], b["percentile_95_ci_percent"], atol=1e-9, rtol=0)
(output_dir / "analysis_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
