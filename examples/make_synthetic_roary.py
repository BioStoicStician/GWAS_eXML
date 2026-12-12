"""Write a Roary-shaped presence/absence table and phenotype CSV for testing.

The real cholera isolates are not public, so the example data is generated.
A handful of gene clusters are given a real association with the phenotype and
the rest are drawn at random, which is what the pipeline should recover: the
planted clusters near the top of the ranking, the noise clusters below them.

    python examples/make_synthetic_roary.py --out-dir examples/synthetic_data
"""

import argparse
import os

import numpy as np
import pandas as pd

METADATA_COLUMNS = [
    "Gene",
    "Non-unique Gene name",
    "Annotation",
    "No. isolates",
    "No. sequences",
    "Avg sequences per isolate",
    "Genome Fragment",
    "Order within Fragment",
    "Accessory Fragment",
    "Accessory Order with Fragment",
    "QC",
    "Min group size nuc",
    "Max group size nuc",
    "Avg group size nuc",
]

PLANTED_GENES = ["toxT", "rtxA", "hlyA_2", "ompU", "tcpA_1"]
PROTECTIVE_GENES = ["lacZ_3", "mshA_2"]


def build_tables(n_strains=120, n_core=400, n_accessory=240, n_unnamed=120, effect=0.75, seed=42):
    rng = np.random.default_rng(seed)
    strain_ids = [f"VC_{index:03d}" for index in range(1, n_strains + 1)]

    phenotype = rng.binomial(1, 0.45, size=n_strains)

    columns = {}

    for index in range(n_core):
        name = f"coreGene_{index + 1}"
        columns[name] = rng.binomial(1, 0.995, size=n_strains)

    for gene in PLANTED_GENES:
        probability = np.where(phenotype == 1, 0.15 + effect * 0.8, 0.15)
        columns[gene] = rng.binomial(1, probability)

    for gene in PROTECTIVE_GENES:
        probability = np.where(phenotype == 1, 0.15, 0.15 + effect * 0.8)
        columns[gene] = rng.binomial(1, probability)

    named_pool = [
        "hsdR", "tetR", "sbp", "vatD", "thiD", "wecD", "luxR", "mutS", "mdtL", "higB",
        "stcE", "torS", "speG", "aspC", "nimR", "phoQ", "bfr", "tufB", "endA", "sodB",
    ]
    for index in range(n_accessory):
        name = f"{named_pool[index % len(named_pool)]}_{index // len(named_pool) + 1}"
        columns[name] = rng.binomial(1, rng.uniform(0.1, 0.9), size=n_strains)

    for index in range(n_unnamed):
        columns[f"group_{index + 1}"] = rng.binomial(1, rng.uniform(0.1, 0.9), size=n_strains)

    matrix = pd.DataFrame(columns, index=strain_ids)

    annotations = {}
    for gene in matrix.columns:
        if gene.startswith("group_"):
            annotations[gene] = "hypothetical protein"
        elif gene.startswith("coreGene_"):
            annotations[gene] = "core housekeeping protein"
        else:
            annotations[gene] = f"{gene.split('_')[0]} family protein"

    presence = matrix.T
    roary = pd.DataFrame(index=presence.index, columns=METADATA_COLUMNS)
    roary["Gene"] = presence.index
    roary["Non-unique Gene name"] = ""
    roary["Annotation"] = [annotations[gene] for gene in presence.index]
    roary["No. isolates"] = presence.sum(axis=1)
    roary["No. sequences"] = presence.sum(axis=1)
    roary["Avg sequences per isolate"] = 1.0
    roary["Genome Fragment"] = 1
    roary["Order within Fragment"] = range(1, len(presence) + 1)
    roary["Accessory Fragment"] = ""
    roary["Accessory Order with Fragment"] = ""
    roary["QC"] = ""
    roary["Min group size nuc"] = 300
    roary["Max group size nuc"] = 1500
    roary["Avg group size nuc"] = 900

    for strain in strain_ids:
        roary[strain] = np.where(presence[strain] == 1, [f"{strain}_{gene}" for gene in presence.index], "")

    labels = pd.DataFrame(
        {
            "strain_id": strain_ids,
            "phenotype": phenotype,
            "severity": np.where(phenotype == 1, "severe", "non_severe"),
        }
    )
    return roary.reset_index(drop=True), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out-dir", default="examples/synthetic_data")
    parser.add_argument("--strains", type=int, default=120)
    parser.add_argument("--effect", type=float, default=0.75,
                        help="Strength of the planted association, 0 to 1 (default: 0.75).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    roary, labels = build_tables(n_strains=args.strains, effect=args.effect, seed=args.seed)

    roary_path = os.path.join(out_dir, "gene_presence_absence.csv")
    labels_path = os.path.join(out_dir, "phenotypes.csv")
    roary.to_csv(roary_path, index=False)
    labels.to_csv(labels_path, index=False)

    print(f"Clusters planted as associated : {PLANTED_GENES}")
    print(f"Clusters planted as protective : {PROTECTIVE_GENES}")
    print(f"Wrote {roary.shape[0]} clusters x {args.strains} strains -> {roary_path}")
    print(f"Wrote phenotypes -> {labels_path}")


if __name__ == "__main__":
    main()
