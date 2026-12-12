"""Turn a Roary presence/absence table into a labelled strain x gene feature matrix."""

import os

import numpy as np
import pandas as pd


class Pangenome_Matrix_Class:
    """Read Roary output and build the binary matrix the classifiers consume.

    Roary writes ``gene_presence_absence.csv`` with fourteen metadata columns
    followed by one column per isolate, holding the locus tag when the isolate
    carries the cluster and an empty cell when it does not. It also writes
    ``gene_presence_absence.Rtab``, which is already binary. Both are accepted.
    """

    METADATA_COLUMNS = (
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
    )

    UNNAMED_PREFIX = "group_"

    def __init__(self, presence_absence_path):
        self.presence_absence_path = os.path.abspath(
            os.path.expanduser(presence_absence_path)
        )
        self.matrix = None
        self.annotation = None

    def load(self):
        """Load the table and return the binary matrix, isolates as rows."""
        if not os.path.isfile(self.presence_absence_path):
            raise FileNotFoundError(
                f"Roary presence/absence table not found: {self.presence_absence_path}"
            )

        if self.presence_absence_path.lower().endswith(".rtab"):
            self.matrix, self.annotation = self._load_rtab()
        else:
            self.matrix, self.annotation = self._load_csv()

        print(
            f"[Pangenome] Loaded {self.matrix.shape[0]} isolates x "
            f"{self.matrix.shape[1]} gene clusters from "
            f"{os.path.basename(self.presence_absence_path)}"
        )
        return self.matrix

    def _load_rtab(self):
        table = pd.read_csv(self.presence_absence_path, sep="\t", index_col=0)
        table.index = self._unique_gene_names(table.index)
        matrix = table.astype("int8").T
        matrix.index.name = "strain_id"
        annotation = pd.Series("", index=matrix.columns, name="Annotation")
        return matrix, annotation

    def _load_csv(self):
        table = pd.read_csv(self.presence_absence_path, low_memory=False)

        missing = [c for c in ("Gene", "Annotation") if c not in table.columns]
        if missing:
            raise ValueError(
                f"{self.presence_absence_path} does not look like a Roary "
                f"gene_presence_absence.csv (missing column(s): {missing})."
            )

        isolate_columns = [c for c in table.columns if c not in self.METADATA_COLUMNS]
        if not isolate_columns:
            raise ValueError(
                f"No isolate columns found in {self.presence_absence_path}; the file "
                "holds only Roary metadata columns."
            )

        gene_names = self._unique_gene_names(table["Gene"].astype(str))
        annotation = pd.Series(
            table["Annotation"].fillna("").astype(str).to_numpy(),
            index=gene_names,
            name="Annotation",
        )

        # A cell holds the locus tag when the isolate carries the cluster, and is
        # empty (or NaN once pandas has read it) when it does not.
        locus_tags = table[isolate_columns].fillna("").astype(str)
        presence = locus_tags.apply(lambda column: column.str.strip() != "")
        presence.index = gene_names
        matrix = presence.astype("int8").T
        matrix.index.name = "strain_id"
        return matrix, annotation

    @staticmethod
    def _unique_gene_names(names):
        """Roary can repeat a gene name across clusters; suffix the duplicates."""
        seen = {}
        unique = []
        for name in pd.Index(names).astype(str):
            if name in seen:
                seen[name] += 1
                unique.append(f"{name}__{seen[name]}")
            else:
                seen[name] = 0
                unique.append(name)
        return pd.Index(unique, name="gene")

    def _require_matrix(self):
        if self.matrix is None:
            self.load()
        return self.matrix

    def gene_frequency(self):
        """Fraction of isolates carrying each cluster."""
        matrix = self._require_matrix()
        return matrix.mean(axis=0).sort_values(ascending=False)

    def accessory_matrix(self, min_fraction=0.05, max_fraction=0.95):
        """Drop clusters that are in (almost) every isolate or (almost) none.

        A cluster present in every isolate carries no signal for a binary
        phenotype, and a cluster seen once cannot be separated from noise.
        """
        matrix = self._require_matrix()
        frequency = matrix.mean(axis=0)
        keep = (frequency >= min_fraction) & (frequency <= max_fraction)
        accessory = matrix.loc[:, keep]
        print(
            f"[Pangenome] Accessory filter {min_fraction:.2f}-{max_fraction:.2f}: "
            f"{matrix.shape[1]} -> {accessory.shape[1]} clusters"
        )
        return accessory

    def split_annotated(self, matrix=None):
        """Split clusters into named genes and unnamed Roary ``group_`` clusters.

        The unnamed clusters are the ones Roary could not match to a gene name;
        the original cholera analysis treated them as a separate feature block
        because they need manual annotation before they can be interpreted.
        """
        matrix = self._require_matrix() if matrix is None else matrix
        is_group = matrix.columns.str.startswith(self.UNNAMED_PREFIX)
        named = matrix.loc[:, ~is_group]
        unnamed = matrix.loc[:, is_group]
        print(
            f"[Pangenome] Named genes: {named.shape[1]} | "
            f"unnamed {self.UNNAMED_PREFIX}* clusters: {unnamed.shape[1]}"
        )
        return named, unnamed

    def attach_labels(
        self,
        label_path,
        strain_column="strain_id",
        label_column="phenotype",
        matrix=None,
        positive_label=None,
    ):
        """Join a phenotype table to the matrix on strain ID.

        Returns ``(features, labels)`` restricted to strains present in both,
        and prints how many rows each side lost so a silent mismatch between
        Prokka prefixes and metadata IDs cannot pass unnoticed.
        """
        matrix = self._require_matrix() if matrix is None else matrix

        labels_table = pd.read_csv(os.path.abspath(os.path.expanduser(label_path)))
        for column in (strain_column, label_column):
            if column not in labels_table.columns:
                raise ValueError(
                    f"Column '{column}' not found in {label_path}. "
                    f"Available columns: {list(labels_table.columns)}"
                )

        labels_table = labels_table[[strain_column, label_column]].dropna()
        labels_table[strain_column] = labels_table[strain_column].astype(str).str.strip()
        labels_table = labels_table.drop_duplicates(subset=strain_column)
        labels_table = labels_table.set_index(strain_column)

        matrix_ids = pd.Index(matrix.index.astype(str).str.strip(), name="strain_id")
        matrix = matrix.set_axis(matrix_ids)

        shared = matrix_ids.intersection(labels_table.index)
        print(
            f"[Pangenome] Strains in matrix: {len(matrix_ids)} | "
            f"in phenotype table: {len(labels_table)} | matched: {len(shared)}"
        )
        if len(shared) == 0:
            raise ValueError(
                "No strain IDs are shared between the Roary matrix and the phenotype "
                "table. The matrix IDs come from the GFF filenames, so they must match "
                f"the '{strain_column}' column. Matrix example: {list(matrix_ids[:3])}; "
                f"phenotype example: {list(labels_table.index[:3])}"
            )

        shared = pd.Index(sorted(shared))
        features = matrix.loc[shared]
        raw_labels = labels_table.loc[shared, label_column]

        if positive_label is not None:
            labels = (raw_labels.astype(str) == str(positive_label)).astype("int8")
            labels.name = f"{label_column}=={positive_label}"
        else:
            labels = self._encode_labels(raw_labels, label_column)

        counts = labels.value_counts().sort_index()
        print(f"[Pangenome] Class balance: {counts.to_dict()}")
        if len(counts) < 2:
            raise ValueError(
                f"The matched phenotype column holds a single class ({counts.to_dict()}); "
                "a classifier needs both classes."
            )
        return features, labels

    @staticmethod
    def _encode_labels(raw_labels, label_column):
        """Map the phenotype column onto 0/1, which every metric here assumes."""
        numeric = pd.to_numeric(raw_labels, errors="coerce")
        if not numeric.isna().any() and set(numeric.unique()) <= {0, 1}:
            labels = numeric.astype("int8")
        else:
            categories = sorted(raw_labels.astype(str).unique())
            if len(categories) != 2:
                raise ValueError(
                    f"Column '{label_column}' holds {len(categories)} distinct values "
                    f"({categories}). Pass positive_label to collapse it to a binary "
                    "phenotype, or supply an already-binary column."
                )
            mapping = {categories[0]: 0, categories[1]: 1}
            print(f"[Pangenome] Label encoding: {mapping}")
            labels = raw_labels.astype(str).map(mapping).astype("int8")
        labels.name = label_column
        return labels

    @staticmethod
    def drop_constant_features(features):
        """Remove columns that do not vary across the matched strains."""
        varying = features.loc[:, features.nunique() > 1]
        dropped = features.shape[1] - varying.shape[1]
        if dropped:
            print(f"[Pangenome] Dropped {dropped} constant column(s) after label matching")
        return varying

    def write_matrix(self, path, matrix=None, labels=None):
        """Write the feature matrix (and labels, when given) to CSV."""
        matrix = self._require_matrix() if matrix is None else matrix
        output = matrix.copy()
        if labels is not None:
            output.insert(0, "label", np.asarray(labels))
        path = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        output.to_csv(path)
        print(f"[Pangenome] Saved {output.shape[0]} x {output.shape[1]} matrix to {path}")
        return path
