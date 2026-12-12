"""GWAS_eXML: explainable machine learning over a bacterial pangenome.

BactSpadProk annotations -> Roary pangenome -> classifier benchmark -> SHAP ranking.
"""

from gwas_exml.classification import Classifier_Benchmark_Class, build_model_zoo
from gwas_exml.feature_selection import Feature_Selector_Class
from gwas_exml.interpretability import Shap_Ranker_Class
from gwas_exml.pangenome_matrix import Pangenome_Matrix_Class
from gwas_exml.roary_runner import Roary_Runner_Class

__all__ = [
    "Roary_Runner_Class",
    "Pangenome_Matrix_Class",
    "Feature_Selector_Class",
    "Classifier_Benchmark_Class",
    "Shap_Ranker_Class",
    "build_model_zoo",
]

__version__ = "1.0.0"
