from . import reference, global_weights, class_weights, confusion, logpool, ordinal
from .base import RULES
from .logpool import fit_logpool, fit_logpool_ridge, apply_pool
from .metrics import ece, ece_binned, classwise_ece, accuracy, logloss, brier, all_metrics
from .shift import em_prior_correction, shift_indices

RULE_LABELS = {
    "MejorModelo(F1)": "Best single model",
    "VotoDuro": "Majority vote",
    "Soft": "Average",
    "Soft_pesoGlobal": "A1 F1-weighted",
    "A2_PseudoBMA+": "A2 pseudo-BMA+",
    "PesosOptimos_global": "A3 stacking",
    "Soft_pesoPorClase_recall": "B1 recall-weighted",
    "VotoLogOdds_NitzanParoush": "B2 log-odds vote",
    "B3_Soft_contraccion": "B3 recall + shrinkage",
    "C1_Bayes_contraccion": "C1 Bayes, beta=1",
    "C2_Bayes_atemperado_rho": "C2, beta=Mef/M",
    "C2_Bayes_atemperado_opt": "C2, fitted beta",
    "D1_LogPool_global_sesgo": "D1 log-pool, global",
    "D1_LogPool_clase_sesgo": "D1 log-pool, per class",
    "Stacking_LogReg": "D2 logistic stacking",
    "E1_Bates_Granger": "E1 Bates-Granger",
    "E2_Odds_proporcionales": "E2 proportional odds",
}
