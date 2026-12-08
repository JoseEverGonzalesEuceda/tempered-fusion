import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import studentized_range

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

RESULTS = [os.path.join(ROOT, "results", "openml_run1"), os.path.join(ROOT, "results", "openml_run2")]
PROBABILITIES = [os.path.join(ROOT, "data", "probabilities", "run1"), os.path.join(ROOT, "data", "probabilities", "run2")]
OUT = os.path.join(ROOT, "results", "analysis")
FIGURES = os.path.join(ROOT, "figures")
ENSEMBLES = ["trees_all_features", "model_families", "ET_random_halves"]
D1, BEST, FREE, NONNEG = "D1_LogPool_global_sesgo", "MejorModelo(F1)", "LogPool_signo_libre", "LogPool_no_negativo_propio"
TABLE_RULES = ["MejorModelo(F1)", "VotoDuro", "Soft", "Soft_pesoGlobal", "A2_PseudoBMA+", "PesosOptimos_global",
               "Soft_pesoPorClase_recall", "B3_Soft_contraccion", "VotoLogOdds_NitzanParoush", "C1_Bayes_contraccion",
               "C2_Bayes_atemperado_rho", "C2_Bayes_atemperado_opt", "D1_LogPool_global_sesgo", "D1_LogPool_clase_sesgo",
               "LogPool_signo_libre", "Stacking_LogReg"]


def load_results(dirs=RESULTS):
    res, diag = [], []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*.csv")):
            if f.endswith("__diagnostico.csv"):
                diag.append(pd.read_csv(f))
            elif not f.endswith("__tiempos.csv"):
                res.append(pd.read_csv(f))
    return pd.concat(res, ignore_index=True), pd.concat(diag, ignore_index=True)


def probability_files(dirs=PROBABILITIES):
    return sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.npz")))


def load_npz(f, floor=1e-6):
    z = np.load(f)
    Po = np.clip(z["P_oof"].astype(float), floor, 1)
    Po /= Po.sum(2, keepdims=True)
    Pt = np.clip(z["P_te"].astype(float), floor, 1)
    Pt /= Pt.sum(2, keepdims=True)
    return Po, z["ytr"].astype(int), Pt, z["yte"].astype(int)


def nemenyi_cd(k, N, alpha=0.05):
    return studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))


def round_half_up(v, d=1):
    return np.floor(10 ** d * v + 0.5) / 10 ** d
