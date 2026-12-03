# Factory Doctor

Round 1 machine-fault classification from vibration recordings and machine metadata. The focused model combines two multiclass models with a specialist for healthy and imbalanced machines.

## Generate predictions

Place the supplied train and test machine CSVs and vibration NPYs, `bearings.csv`, and `sample_submission.csv` beside the scripts. In a Python 3.11 environment, run

```sh
python -m pip install numpy pandas scipy "scikit-learn>=1.4" threadpoolctl
python focus_model.py --submit
```

The script writes and verifies `submission_focus.csv`.

## Local validation

```sh
python benchmark.py base:71 bands:71 base:117 bands:117
python focus_model.py
python label_audit.py
```

The benchmark generates held-out predictions for two five-fold runs. The audit flags suspected label errors and evaluates excluding them within each training fold. Keep the code and competition files within the team.
