import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = ("upd", "precision", "recall", "ndcg")
GROUP_KEYS = ("setting", "method", "lambda", "n0", "groupType", "group")
TEST_KEYS = ("selectionCriteria", *GROUP_KEYS)
TEST_METRICS = ("testUPD", "testPrecision", "testRecall", "testNDCG")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Summarize calibration results, optionally averaging across split seeds."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more calibration results.csv files. The legacy second positional output directory is supported.",
    )
    parser.add_argument("--out", help="Output directory (default: analysis beside the first input).")
    parser.add_argument(
        "--include-selected-test",
        action="store_true",
        help="Also summarize the selected_on_validation.csv beside each validation input.",
    )
    args = parser.parse_args()

    paths = list(args.paths)
    output = args.out
    if output is None and len(paths) == 2 and Path(paths[1]).suffix.lower() != ".csv":
        output = paths.pop()
    if not paths:
        parser.error("Provide at least one results.csv path.")
    if output is None:
        output = str(Path(paths[0]).resolve().parent / "analysis")
    return paths, output, args.include_selected_test


def read_run_manifest(results_path):
    manifest_path = results_path.parent / "manifest.txt"
    if not manifest_path.is_file():
        return {}
    entries = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            entries[key.strip()] = value.strip()
    seed = entries.get("splitSeed", "")
    if not seed.isascii() or not seed.isdigit():
        raise ValueError(f"{manifest_path} must record an integer splitSeed.")
    return entries


def is_validation_run(manifest):
    if "resultsScope" in manifest:
        return manifest["resultsScope"] == "validation"
    # Earlier validation runs recorded the inner split and selected-only test scope.
    return (
        manifest.get("validationSplitSeed", "").isdigit()
        and manifest.get("testResultsScope") == "selected validation settings only"
    )


def load_selected_test(path, manifest, validation):
    test_path = path.with_name("selected_on_validation.csv")
    test = pd.read_csv(test_path)
    required = {*TEST_KEYS, *TEST_METRICS, "validationUPD", "validationNDCG",
                "testUsers", "testScoredUsers"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"{test_path} is missing required columns: {sorted(missing)}")

    selected = set(filter(None, manifest.get("selectedSettings", "").split(",")))
    if not selected or set(test["setting"]) != selected:
        raise ValueError(f"{test_path} must contain exactly the manifest's selectedSettings.")
    keys = list(GROUP_KEYS)
    validation_rows = validation.loc[validation["setting"].isin(selected), keys + ["upd", "ndcg"]]
    paired = test.merge(validation_rows, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all() or not np.allclose(
        paired[["validationUPD", "validationNDCG"]], paired[["upd", "ndcg"]], rtol=0, atol=1e-12
    ):
        raise ValueError(f"{test_path} does not match the validation rows in {path}.")
    return test


def load_runs(paths, *, include_selected_test=False):
    required = set(GROUP_KEYS) | set(METRICS)
    validation_required = len(paths) > 1 or include_selected_test
    validation_runs = []
    test_runs = []
    validation_only = True
    seen_seeds = set()
    seen_paths = set()
    for path in paths:
        resolved = Path(path).resolve()
        if resolved in seen_paths:
            raise ValueError(f"{path} was provided more than once; provide each seed's results.csv exactly once.")
        seen_paths.add(resolved)
        manifest = read_run_manifest(resolved)
        is_validation = is_validation_run(manifest)
        if validation_required and not is_validation:
            raise ValueError(
                f"{path}: expected validation results with a matching manifest.txt. "
                "Legacy held-out sweeps can only be summarized on their own."
            )
        validation_only = validation_only and is_validation
        seed = str(int(manifest["splitSeed"])) if manifest else "single"
        if seed in seen_seeds:
            raise ValueError(f"More than one input uses splitSeed={seed}; provide one run per seed.")
        seen_seeds.add(seed)

        frame = pd.read_csv(resolved)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        if frame.empty or frame.duplicated(list(GROUP_KEYS)).any():
            raise ValueError(f"{path}: expected one result per setting and group.")
        frame["seed"] = seed
        validation_runs.append(frame)

        if include_selected_test:
            test = load_selected_test(resolved, manifest, frame)
            test.insert(0, "seed", seed)
            test_runs.append(test)
    return (
        pd.concat(validation_runs, ignore_index=True),
        pd.concat(test_runs, ignore_index=True) if test_runs else None,
        validation_only,
    )

def curve(sub, x_metric="upd", y_metric="ndcg"):
    """Return x/y values sorted by x for interpolation or plotting."""
    sub = sub.sort_values(x_metric)
    return sub[x_metric].to_numpy(), sub[y_metric].to_numpy()


def family(data, name):
    """Rows for a method family, each including the lambda=0 baseline anchor."""
    base = data[data.method == "baseline"]
    if name == "cp":
        return pd.concat([base, data[data.method == "cp"]])
    n0 = int(name.split("=")[1])
    return pd.concat([base, data[(data.method == "ha") & (data.n0 == n0)]])


def aggregate_metrics(data, keys=GROUP_KEYS, metrics=METRICS):
    aggregations = {}
    for metric in metrics:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_std"] = (metric, lambda values: values.std(ddof=1))
    aggregations["seedCount"] = ("seed", "nunique")
    summary = data.groupby(list(keys), dropna=False).agg(**aggregations).reset_index()
    std_columns = [f"{metric}_std" for metric in metrics]
    summary[std_columns] = summary[std_columns].fillna(0.0)
    return summary.sort_values(["setting", "groupType", "group"]).reset_index(drop=True)


def matched_gain_by_seed(data, groups, n0_values):
    rows = []
    for seed in sorted(data.seed.unique()):
        seed_data = data[data.seed == seed]
        for group_type, group in groups:
            group_data = seed_data[
                (seed_data.groupType == group_type) & (seed_data.group == group)
            ]
            cp_x, cp_y = curve(family(group_data, "cp"))
            for n0 in n0_values:
                ha_x, ha_y = curve(family(group_data, f"n0={n0}"))
                low, high = max(cp_x.min(), ha_x.min()), min(cp_x.max(), ha_x.max())
                row = {
                    "seed": seed,
                    "groupType": group_type,
                    "group": group,
                    "n0": n0,
                    "overlap": "none",
                    "mean_ndcg_gain": np.nan,
                    "min_gain": np.nan,
                    "max_gain": np.nan,
                    "share_grid_ha_better": np.nan,
                }
                if low < high:
                    grid = np.linspace(low, high, 50)
                    differences = np.interp(grid, ha_x, ha_y) - np.interp(grid, cp_x, cp_y)
                    row.update(
                        overlap=f"{low:.3f}-{high:.3f}",
                        mean_ndcg_gain=float(differences.mean()),
                        min_gain=float(differences.min()),
                        max_gain=float(differences.max()),
                        share_grid_ha_better=float((differences > 0).mean()),
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_matched_gain(per_seed):
    valid = per_seed.dropna(subset=["mean_ndcg_gain"])
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "groupType",
                "group",
                "n0",
                "overlap",
                "mean_ndcg_gain",
                "std_ndcg_gain",
                "seeds_ha_better",
                "seedCount",
            ]
        )
    summary = (
        valid.groupby(["groupType", "group", "n0"], dropna=False)
        .agg(
            overlap=("overlap", lambda values: ";".join(sorted(set(values)))),
            mean_ndcg_gain=("mean_ndcg_gain", "mean"),
            std_ndcg_gain=("mean_ndcg_gain", lambda values: values.std(ddof=1)),
            seeds_ha_better=("mean_ndcg_gain", lambda values: int((values > 0).sum())),
            seedCount=("seed", "nunique"),
        )
        .reset_index()
    )
    summary["std_ndcg_gain"] = summary["std_ndcg_gain"].fillna(0.0)
    return summary


def main():
    input_paths, output_dir, include_selected_test = parse_arguments()
    data, test, validation_only = load_runs(input_paths, include_selected_test=include_selected_test)
    os.makedirs(output_dir, exist_ok=True)
    summary = aggregate_metrics(data)
    summary.to_csv(os.path.join(output_dir, "all_settings_by_group.csv"), index=False)
    data.to_csv(os.path.join(output_dir, "all_settings_by_group_by_seed.csv"), index=False)
    if test is not None:
        test.to_csv(os.path.join(output_dir, "selected_test_by_seed.csv"), index=False)
        test_summary = aggregate_metrics(test, TEST_KEYS, TEST_METRICS)
        test_summary.to_csv(os.path.join(output_dir, "selected_test_summary.csv"), index=False)

    n0_values = sorted(data.loc[data.method == "ha", "n0"].dropna().astype(int).unique())
    groups = sorted(
        {
            (row.groupType, row.group)
            for row in summary[["groupType", "group"]].itertuples(index=False)
        }
    )
    families = ["cp"] + [f"ha N0={value}" for value in n0_values]

    plot_columns = min(3, len(groups))
    plot_rows = math.ceil(len(groups) / plot_columns)
    figure, axes = plt.subplots(
        plot_rows, plot_columns, figsize=(5 * plot_columns, 4 * plot_rows), sharex=False
    )
    axes = np.asarray(axes).reshape(-1)
    for index, (group_type, group) in enumerate(groups):
        axis = axes[index]
        group_data = summary[
            (summary.groupType == group_type) & (summary.group == group)
        ]
        for family_name in families:
            subset = family(group_data, "cp" if family_name == "cp" else family_name.replace("ha ", ""))
            subset = subset.sort_values("upd_mean")
            axis.errorbar(
                subset["upd_mean"],
                subset["ndcg_mean"],
                xerr=subset["upd_std"],
                yerr=subset["ndcg_std"],
                marker="o",
                capsize=2,
                label=family_name,
            )
        axis.set_title(f"{group_type}: {group}")
        axis.set_xlabel("Mean UPD (lower = better aligned)")
        axis.set_ylabel("Mean NDCG@10")
        axis.grid(alpha=0.3)
    for axis in axes[len(groups) :]:
        axis.set_visible(False)
    axes[0].legend()
    relevance = "Validation relevance" if validation_only else "Mean relevance"
    figure.suptitle(f"{relevance} vs popularity alignment across split seeds (error bars = 1 SD)")
    figure.tight_layout()
    figure.savefig(os.path.join(output_dir, "ndcg_vs_upd.png"), dpi=150)
    plt.close(figure)

    per_seed = matched_gain_by_seed(data, groups, n0_values)
    per_seed.to_csv(os.path.join(output_dir, "matched_upd_by_seed.csv"), index=False)
    matched = summarize_matched_gain(per_seed)
    matched.to_csv(os.path.join(output_dir, "matched_upd_comparison.csv"), index=False)

    history = matched[matched.groupType == "history"]
    if not history.empty:
        buckets = [name for name in ("short", "medium", "long") if name in set(history.group)]
        n0s = sorted(history.n0.unique())
        positions = np.arange(len(buckets))
        width = 0.8 / max(1, len(n0s))
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for index, n0 in enumerate(n0s):
            rows = history[history.n0 == n0].set_index("group").reindex(buckets)
            axis.bar(
                positions + (index - (len(n0s) - 1) / 2) * width,
                rows["mean_ndcg_gain"],
                width,
                yerr=rows["std_ndcg_gain"],
                capsize=3,
                label=f"N0={n0}",
            )
        axis.axhline(0, color="k", lw=0.8)
        axis.set_xticks(positions, buckets)
        axis.set_ylabel("Mean NDCG@10 gain over fixed CP")
        axis.set_xlabel("History bucket")
        title = "Validation matched-UPD gain" if validation_only else "Matched-UPD gain"
        axis.set_title(
            f"{title} (error bars = 1 SD)\n"
            "Interpolated within each seed’s overlapping UPD range"
        )
        axis.legend()
        figure.tight_layout()
        figure.savefig(os.path.join(output_dir, "gain_by_history_bucket.png"), dpi=150)
        plt.close(figure)

        print("\nMatched-UPD NDCG@10 gain by history bucket (mean +/- SD):")
        print(
            history[["n0", "group", "mean_ndcg_gain", "std_ndcg_gain", "seeds_ha_better", "seedCount"]]
            .sort_values(["n0", "group"])
            .round(5)
            .to_string(index=False)
        )
        print("seeds_ha_better counts splits where the per-seed matched-UPD mean gain is positive.")

    print(f"\nAveraged {data.seed.nunique()} split seed(s) from {len(input_paths)} results file(s).")
    print(f"Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
