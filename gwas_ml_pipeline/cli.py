"""Unified command line interface: `gwas-ml-pipeline`."""

import argparse
import os
import shlex
import shutil
import sys

import pandas as pd

from gwas_ml_pipeline import __version__
from gwas_ml_pipeline.classification import Classifier_Benchmark_Class
from gwas_ml_pipeline.feature_selection import Feature_Selector_Class
from gwas_ml_pipeline.interpretability import Shap_Ranker_Class
from gwas_ml_pipeline.pangenome_matrix import Pangenome_Matrix_Class
from gwas_ml_pipeline.plots import (
    plot_benchmark,
    plot_feature_importance,
    plot_feature_sweep,
    plot_shap_group_means,
    save_figure,
)
from gwas_ml_pipeline.roary_runner import Roary_Runner_Class


def _parse_extra_args(raw_value):
    return shlex.split(raw_value) if raw_value else []


def _ensure_dir(path):
    os.makedirs(os.path.abspath(os.path.expanduser(path)), exist_ok=True)
    return os.path.abspath(os.path.expanduser(path))


def _write_table(frame, out_dir, name):
    path = os.path.join(out_dir, name)
    frame.to_csv(path)
    print(f"[Output] {path}")
    return path


def _add_roary_args(parser):
    parser.add_argument("-b", "--base-path", default=None,
                        help="BactSpadProk workspace holding Prokka_Annotated_Files/ (omit for a prompt).")
    parser.add_argument("--gff-dir", default=None,
                        help="GFF folder, if it is not <base-path>/Prokka_Annotated_Files.")
    parser.add_argument("--roary-out", default=None,
                        help="Roary output folder (default: <base-path>/Roary_Output).")
    parser.add_argument("-p", "--threads", type=int, default=8, help="Threads for Roary (default: 8).")
    parser.add_argument("-i", "--identity", type=int, default=95,
                        help="Minimum BLASTp percentage identity (default: 95).")
    parser.add_argument("--core-definition", type=int, default=99,
                        help="Percentage of isolates a gene must be in to count as core (default: 99).")
    parser.add_argument("--no-split-paralogs", action="store_true",
                        help="Pass -s to Roary so paralogs are not split into separate clusters.")
    parser.add_argument("--align-core", action="store_true",
                        help="Also build a core gene alignment with MAFFT (-e -n). Slower.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse an existing gene_presence_absence.csv instead of rerunning Roary.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the Roary command without running it.")
    parser.add_argument("--roary-extra", default="",
                        help="Additional quoted flags passed straight to roary.")


def _add_matrix_args(parser):
    parser.add_argument("-r", "--presence-absence", required=True,
                        help="Roary gene_presence_absence.csv (or .Rtab).")
    parser.add_argument("-l", "--labels", required=True,
                        help="CSV of phenotypes, one row per strain.")
    parser.add_argument("--strain-column", default="strain_id",
                        help="Strain ID column in the phenotype CSV (default: strain_id).")
    parser.add_argument("--label-column", default="phenotype",
                        help="Phenotype column in the phenotype CSV (default: phenotype).")
    parser.add_argument("--positive-label", default=None,
                        help="Value of the phenotype column treated as class 1.")
    parser.add_argument("--min-fraction", type=float, default=0.05,
                        help="Drop clusters carried by fewer than this fraction of strains (default: 0.05).")
    parser.add_argument("--max-fraction", type=float, default=0.95,
                        help="Drop clusters carried by more than this fraction of strains (default: 0.95).")
    parser.add_argument("--feature-set", default="all", choices=["all", "named", "unnamed"],
                        help="Use every cluster, only named genes, or only unnamed group_* clusters.")


def _add_model_args(parser):
    parser.add_argument("--folds", type=int, default=5, help="Cross-validation folds (default: 5).")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Repeats of the stratified k-fold split (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--top-features", type=int, default=20,
                        help="Clusters carried from the ranking into the models (default: 20).")
    parser.add_argument("--selector", default="random_forest",
                        choices=["xgboost", "random_forest", "extra_trees", "consensus"],
                        help="Ranking used to pick the top clusters (default: random_forest).")
    parser.add_argument("--stack", type=int, default=3,
                        help="Stack this many top models (0 disables stacking; default: 3).")
    parser.add_argument("--explain-model", default="RandomForest",
                        help="Tree model fitted for the SHAP stage (default: RandomForest).")
    parser.add_argument("--no-plots", action="store_true", help="Skip writing figures.")


def _load_matrix(args):
    pangenome = Pangenome_Matrix_Class(args.presence_absence)
    pangenome.load()
    matrix = pangenome.accessory_matrix(
        min_fraction=args.min_fraction, max_fraction=args.max_fraction
    )

    if args.feature_set != "all":
        named, unnamed = pangenome.split_annotated(matrix)
        matrix = named if args.feature_set == "named" else unnamed
        if matrix.shape[1] == 0:
            raise SystemExit(
                f"The '{args.feature_set}' feature set is empty after filtering. "
                "Widen --min-fraction/--max-fraction or use --feature-set all."
            )

    features, labels = pangenome.attach_labels(
        args.labels,
        strain_column=args.strain_column,
        label_column=args.label_column,
        matrix=matrix,
        positive_label=args.positive_label,
    )
    features = pangenome.drop_constant_features(features)
    return pangenome, features, labels


def run_roary(args):
    runner = Roary_Runner_Class(
        base_path=args.base_path,
        gff_dir=args.gff_dir,
        output_dir=args.roary_out,
        threads=args.threads,
        identity=args.identity,
        core_definition=args.core_definition,
        split_paralogs=not args.no_split_paralogs,
        align_core=args.align_core,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
        extra_args=_parse_extra_args(args.roary_extra),
    )
    summary = runner.run()
    return 0 if summary["status"] in ("succeeded", "skipped", "dry-run") else 1


def run_matrix(args):
    out_dir = _ensure_dir(args.out_dir)
    _, features, labels = _load_matrix(args)
    output = features.copy()
    output.insert(0, "label", labels.to_numpy())
    _write_table(output, out_dir, "feature_matrix.csv")
    print(f"[Matrix] {features.shape[0]} strains x {features.shape[1]} clusters")
    return 0


def run_train(args):
    out_dir = _ensure_dir(args.out_dir)
    _, features, labels = _load_matrix(args)

    selector = Feature_Selector_Class(random_state=args.seed)
    rankings = selector.rank(features, labels)
    for name, importance in rankings.items():
        _write_table(importance.to_frame(), out_dir, f"importance_{name}.csv")
        if not args.no_plots:
            figure = plot_feature_importance(importance, title=f"{name} feature selection")
            save_figure(figure, os.path.join(out_dir, f"importance_{name}.png"))

    if args.selector == "consensus":
        chosen = list(selector.consensus(args.top_features).index)
    else:
        if args.selector not in rankings:
            raise SystemExit(
                f"Ranking '{args.selector}' is unavailable (is xgboost installed?). "
                f"Available: {sorted(rankings)}"
            )
        chosen = selector.top_features(args.selector, args.top_features)
    print(f"[Train] Carrying {len(chosen)} cluster(s) selected by {args.selector}")

    benchmark = Classifier_Benchmark_Class(
        n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed
    )
    results = benchmark.evaluate(features[chosen], labels)
    print(results.round(3).to_string())

    if args.stack > 0:
        benchmark.stack(features[chosen], labels, n_base=args.stack)
        results = benchmark.results
        print(results.round(3).to_string())

    _write_table(results, out_dir, "classifier_benchmark.csv")

    sweep = benchmark.feature_sweep(
        features, labels, chosen, model_name="RandomForest", max_features=len(chosen)
    )
    _write_table(sweep, out_dir, "feature_sweep.csv")

    if not args.no_plots:
        save_figure(plot_benchmark(results), os.path.join(out_dir, "classifier_benchmark.png"))
        save_figure(plot_feature_sweep(sweep), os.path.join(out_dir, "feature_sweep.png"))

    pd.Series(chosen, name="selected_feature").to_csv(
        os.path.join(out_dir, "selected_features.csv"), index=False
    )
    print(f"[Output] {os.path.join(out_dir, 'selected_features.csv')}")
    return 0


def run_explain(args):
    out_dir = _ensure_dir(args.out_dir)
    pangenome, features, labels = _load_matrix(args)

    selected_path = os.path.join(out_dir, "selected_features.csv")
    if os.path.isfile(selected_path):
        chosen = [
            name
            for name in pd.read_csv(selected_path)["selected_feature"].tolist()
            if name in features.columns
        ]
        print(f"[Explain] Reusing {len(chosen)} cluster(s) from {selected_path}")
    else:
        selector = Feature_Selector_Class(random_state=args.seed)
        selector.rank(features, labels)
        chosen = (
            list(selector.consensus(args.top_features).index)
            if args.selector == "consensus"
            else selector.top_features(args.selector, args.top_features)
        )

    benchmark = Classifier_Benchmark_Class(
        n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed
    )
    model_name, model = benchmark.fit_best(features[chosen], labels, model_name=args.explain_model)

    ranker = Shap_Ranker_Class(model, features[chosen], random_state=args.seed)
    ranker.explain()
    table = ranker.top_table(n_features=len(chosen), annotation=pangenome.annotation)
    _write_table(table, out_dir, "shap_importance.csv")
    print(table.round(4).to_string())

    group_names = {0: f"{args.label_column} = 0", 1: f"{args.label_column} = 1"}
    group_means = ranker.group_means(labels, correct_only=True, group_names=group_names)
    _write_table(group_means, out_dir, "shap_group_means.csv")
    _write_table(ranker.values_frame(), out_dir, "shap_values.csv")

    if not args.no_plots:
        save_figure(plot_shap_group_means(group_means), os.path.join(out_dir, "shap_group_means.png"))
        save_figure(
            plot_feature_importance(
                ranker.importance(), title=f"SHAP importance ({model_name})"
            ),
            os.path.join(out_dir, "shap_importance.png"),
        )
    return 0


def run_all(args):
    if args.presence_absence is None:
        runner = Roary_Runner_Class(
            base_path=args.base_path,
            gff_dir=args.gff_dir,
            output_dir=args.roary_out,
            threads=args.threads,
            identity=args.identity,
            core_definition=args.core_definition,
            split_paralogs=not args.no_split_paralogs,
            align_core=args.align_core,
            skip_existing=args.skip_existing,
            dry_run=args.dry_run,
            extra_args=_parse_extra_args(args.roary_extra),
        )
        summary = runner.run()
        if summary["status"] not in ("succeeded", "skipped"):
            print(f"[Run] Stopping after the Roary stage (status: {summary['status']}).")
            return 0 if summary["status"] == "dry-run" else 1
        args.presence_absence = runner.presence_absence_path

    exit_code = run_train(args)
    if exit_code != 0:
        return exit_code
    return run_explain(args)


def run_check(args):
    print(f"GWAS ML Pipeline {__version__}")
    print(f"  python           : {sys.version.split()[0]}")
    roary_path = shutil.which("roary")
    print(f"  roary            : {roary_path or 'NOT FOUND (needed only for the roary stage)'}")
    for module in ("numpy", "pandas", "sklearn", "shap", "matplotlib", "xgboost", "lightgbm", "catboost"):
        try:
            imported = __import__(module)
            print(f"  {module:<17}: {getattr(imported, '__version__', 'installed')}")
        except ImportError:
            optional = module in ("xgboost", "lightgbm", "catboost")
            print(f"  {module:<17}: {'not installed (optional)' if optional else 'MISSING'}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="gwas-ml-pipeline",
        description=(
            "Pangenome machine-learning pipeline: Roary on BactSpadProk annotations, "
            "then a classifier benchmark and SHAP ranking over gene presence/absence."
        ),
    )
    parser.add_argument("--version", action="version", version=f"gwas-ml-pipeline {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check", help="Report tool and library versions.")
    check_parser.set_defaults(func=run_check)

    roary_parser = subparsers.add_parser("roary", help="Run Roary on a folder of Prokka GFF files.")
    _add_roary_args(roary_parser)
    roary_parser.set_defaults(func=run_roary)

    matrix_parser = subparsers.add_parser("matrix", help="Build the labelled feature matrix only.")
    _add_matrix_args(matrix_parser)
    matrix_parser.add_argument("-o", "--out-dir", default="gwas_ml_results", help="Output folder.")
    matrix_parser.set_defaults(func=run_matrix)

    train_parser = subparsers.add_parser("train", help="Rank features and benchmark classifiers.")
    _add_matrix_args(train_parser)
    _add_model_args(train_parser)
    train_parser.add_argument("-o", "--out-dir", default="gwas_ml_results", help="Output folder.")
    train_parser.set_defaults(func=run_train)

    explain_parser = subparsers.add_parser("explain", help="Fit a tree model and rank clusters with SHAP.")
    _add_matrix_args(explain_parser)
    _add_model_args(explain_parser)
    explain_parser.add_argument("-o", "--out-dir", default="gwas_ml_results", help="Output folder.")
    explain_parser.set_defaults(func=run_explain)

    run_parser = subparsers.add_parser("run", help="Roary, then training, then SHAP, in one command.")
    _add_roary_args(run_parser)
    _add_model_args(run_parser)
    run_parser.add_argument("-r", "--presence-absence", default=None,
                            help="Skip the Roary stage and start from this presence/absence table.")
    run_parser.add_argument("-l", "--labels", required=True, help="CSV of phenotypes, one row per strain.")
    run_parser.add_argument("--strain-column", default="strain_id")
    run_parser.add_argument("--label-column", default="phenotype")
    run_parser.add_argument("--positive-label", default=None)
    run_parser.add_argument("--min-fraction", type=float, default=0.05)
    run_parser.add_argument("--max-fraction", type=float, default=0.95)
    run_parser.add_argument("--feature-set", default="all", choices=["all", "named", "unnamed"])
    run_parser.add_argument("-o", "--out-dir", default="gwas_ml_results", help="Output folder.")
    run_parser.set_defaults(func=run_all)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
