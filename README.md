# tempered-fusion

Code and data for the article

> J. E. Gonzales and J. A. Conejero. *Tempered fusion of correlated probabilistic classifiers: exact exponents, a taxonomy of combination rules, and calibration under distribution shift.* Machine Learning with Applications (submitted).

## Contents

| Folder | Content |
|---|---|
| `tempered_fusion/` | The combination rules (families A to E, Table 1) and the metrics |
| `experiments/` | Latent-score simulations, digits ensembles and the OpenML benchmark |
| `analysis/` | Tables, figures and appendix analyses computed from the saved results |
| `tests/` | Numerical check of Theorem 1 |
| `results/` | Per-data-set results of the two OpenML runs (CSV) |
| `data/` | Member probabilities of the OpenML benchmark (three zip files) |

## Installation

```
pip install -r requirements.txt
```

Python 3.11 or later.

## Data

Unzip the three files in `data/` from the repository root:

```
unzip data/probabilities_run1.zip
unzip data/probabilities_run2_part1.zip
unzip data/probabilities_run2_part2.zip
```

This creates `data/probabilities/run1` and `data/probabilities/run2`, one `.npz` file per data set, ensemble and split, with arrays `P_oof` (out-of-fold probabilities, models x objects x classes), `ytr`, `P_te` and `yte`.

## Reproducing the article

| Article | Command |
|---|---|
| Table 3, Figure 1 (simulations) | `python experiments/simulations.py` |
| Table D.3 (negative exponent, learning curve) | `python experiments/negative_exponents.py` |
| Table 4, Figure 2 (digits) | `python experiments/digits.py` |
| OpenML benchmark from scratch (optional, several hours) | `python experiments/openml_benchmark.py --run 1` and `--run 2` |
| Tables 5 and 6, diversity and temperature statistics | `python analysis/openml_results.py` |
| Diversity measures (Q, disagreement) | `python analysis/diversity.py` |
| Refit of the rules used in Appendix D | `python analysis/refit.py` |
| Stability of exponents, ridge variant | `python analysis/exponents.py` |
| Table D.1, Table D.4 (label shift), hybrid output | `python analysis/robustness.py` |
| Table D.2 (calibration-set size) | `python analysis/calibration_size.py` |
| Member temperatures | `python analysis/temperatures.py` |
| Figures 1 to 6 | `python analysis/figures.py` |
| Test of Theorem 1 | `pytest tests` |

The stellar-spectra application (Table 7) is not included in this repository. The IACOB spectra can be obtained from the IACOB spectroscopic database, https://research.iac.es/proyecto/iacob/iacobcat/ (spectra not yet released are available on request to the IACOB team).

`analysis/refit.py` must run before `exponents.py` and `robustness.py`. Outputs go to `results/` and `figures/`.

## Rule names

The results files use the internal names below.

| Article | Internal name |
|---|---|
| Best single model | `MejorModelo(F1)` |
| Majority vote | `VotoDuro` |
| Average | `Soft` |
| A1 F1-weighted | `Soft_pesoGlobal` |
| A2 pseudo-BMA+ | `A2_PseudoBMA+` |
| A3 stacking | `PesosOptimos_global` |
| B1 recall-weighted | `Soft_pesoPorClase_recall` |
| B2 log-odds vote | `VotoLogOdds_NitzanParoush` |
| B3 recall with shrinkage | `B3_Soft_contraccion` |
| C1 Bayes, beta = 1 | `C1_Bayes_contraccion` |
| C2, beta = Mef/M | `C2_Bayes_atemperado_rho` |
| C2, fitted beta | `C2_Bayes_atemperado_opt` |
| D1 log-pool, global | `D1_LogPool_global_sesgo` |
| D1 log-pool, per class | `D1_LogPool_clase_sesgo` |
| D2 logistic stacking | `Stacking_LogReg` |
| E1 Bates-Granger | `E1_Bates_Granger` |
| E2 proportional odds | `E2_Odds_proporcionales` |
| Log-pool, free sign | `LogPool_signo_libre` |
| Log-pool, non-negative | `LogPool_no_negativo_propio` |

## Example

```python
import tempered_fusion as tf

rule = tf.RULES["D1_LogPool_global_sesgo"]().fit(P_oof, y_train)
P = rule.predict_proba(P_test)
```

`P_oof` and `P_test` have shape (models, objects, classes).

## License

MIT
