"""GWAS ML Pipeline: BactSpadProk annotations -> Roary pangenome -> classifier -> SHAP."""

from gwas_ml_pipeline.classification import Classifier_Benchmark_Class, build_model_zoo
from gwas_ml_pipeline.feature_selection import Feature_Selector_Class
from gwas_ml_pipeline.interpretability import Shap_Ranker_Class
from gwas_ml_pipeline.pangenome_matrix import Pangenome_Matrix_Class
from gwas_ml_pipeline.roary_runner import Roary_Runner_Class

__all__ = [
    "Roary_Runner_Class",
    "Pangenome_Matrix_Class",
    "Feature_Selector_Class",
    "Classifier_Benchmark_Class",
    "Shap_Ranker_Class",
    "build_model_zoo",
]

__version__ = "1.0.0"
