import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

RULES = ["MejorModelo(F1)", "VotoDuro", "Soft", "Soft_pesoGlobal", "A2_PseudoBMA+", "PesosOptimos_global",
         "Soft_pesoPorClase_recall", "B3_Soft_contraccion", "VotoLogOdds_NitzanParoush",
         "C1_Bayes_contraccion", "C2_Bayes_atemperado_rho", "C2_Bayes_atemperado_opt",
         "D1_LogPool_global_sesgo", "D1_LogPool_clase_sesgo", "Stacking_LogReg"]
ORDINAL_RULES = ["E1_Bates_Granger", "E2_Odds_proporcionales"]


class Subset(BaseEstimator, ClassifierMixin):
    def __init__(self, est=None, cols=None):
        self.est, self.cols = est, cols

    def fit(self, X, y):
        self.m_ = clone(self.est).fit(X[:, self.cols], y)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X[:, self.cols])


def digits_ensembles(seed):
    r = np.random.default_rng(seed)
    perm = r.permutation(64)
    et = ExtraTreesClassifier(300, random_state=seed, n_jobs=-1)
    return {
        "trees, all features": [
            RandomForestClassifier(300, random_state=seed, n_jobs=-1),
            ExtraTreesClassifier(300, random_state=seed, n_jobs=-1),
            HistGradientBoostingClassifier(random_state=seed),
            LGBMClassifier(n_estimators=200, verbose=-1, random_state=seed),
            XGBClassifier(n_estimators=200, max_depth=4, random_state=seed, n_jobs=4),
            CatBoostClassifier(iterations=300, verbose=0, random_seed=seed, thread_count=4, allow_writing_files=False)],
        "ExtraTrees, overlapping halves": [Subset(et, np.sort(r.choice(64, 32, replace=False))) for _ in range(6)],
        "ExtraTrees, disjoint sixths": [Subset(et, np.sort(c)) for c in np.array_split(perm, 6)],
        "six model families": [
            make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
            make_pipeline(StandardScaler(), KNeighborsClassifier(10)),
            GaussianNB(),
            make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
            RandomForestClassifier(300, random_state=seed, n_jobs=-1),
            make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=1000, random_state=seed))]}


def openml_ensembles(seed, d, gpu=False):
    gpu_xgb = dict(device="cuda") if gpu else {}
    gpu_cat = dict(task_type="GPU", devices="0") if gpu else dict(thread_count=-1)
    r = np.random.default_rng(seed)
    ens = {
        "trees_all_features": [
            RandomForestClassifier(300, n_jobs=-1, random_state=seed),
            ExtraTreesClassifier(300, n_jobs=-1, random_state=seed),
            HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed),
            LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbosity=-1, random_state=seed),
            XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist", random_state=seed, **gpu_xgb),
            CatBoostClassifier(iterations=500, learning_rate=0.08, depth=6, verbose=0, random_seed=seed, allow_writing_files=False, **gpu_cat)],
        "model_families": [
            make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
            make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
            make_pipeline(StandardScaler(), GaussianNB()),
            make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
            RandomForestClassifier(300, n_jobs=-1, random_state=seed),
            make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=1000, early_stopping=True, random_state=seed))],
    }
    if d >= 8:
        et = ExtraTreesClassifier(300, n_jobs=-1, random_state=seed)
        h = max(2, d // 2)
        ens["ET_random_halves"] = [Subset(et, np.sort(r.choice(d, h, replace=False))) for _ in range(6)]
    return ens
