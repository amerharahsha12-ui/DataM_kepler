# Stage 3: Decision Tree and Random Forest

| File | Description |
|---|---|
| `kepler-dt-rf.ipynb` | Notebook with explanations and results (run on Kaggle, scikit-learn 1.6.1) |
| `model_dt_rf.py` | Script version, for running on a local clone |
| `../results/stage3_summary.csv` | Final scores |
| `../results/stage3_final_models.joblib` | The four trained models |
| `../results/confusion_matrices.png`, `../results/feature_importance_*.png` | Figures |

## Results

| Setting | Model | CV Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---|---|---|---|
| With flags | Decision Tree | 0.8437 | 0.8820 | 0.8431 |
| With flags | Random Forest | 0.8700 | 0.8910 | 0.8538 |
| Without flags | Decision Tree | 0.6864 | 0.7156 | 0.6730 |
| Without flags | Random Forest | 0.7322 | 0.7624 | 0.7250 |

Always predicting the largest class gives 0.5082 accuracy and 0.2247 Macro-F1.

Running the script again overwrites the files in `../results`. Another scikit-learn version may give slightly different numbers.
