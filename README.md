# KMA Flood Susceptibility XAI

Code for the manuscript *"From Black-Box to Transparency: Explainable ML/DL-Based Flood Susceptibility Mapping and Inter-Model Agreement Analysis in Kochi, India"* (Journal of Hydrology: Regional Studies, under review).

Five models (SVM, RF, XGBoost, ANN, 1D-CNN) are trained and validated with spatial block cross-validation, compared through inter-model agreement and field checks, and the 1D-CNN is interpreted with SHAP.

## Notebooks (run in order)

| Notebook | Content |
|---|---|
| `01_build_dataset` | Align the conditioning-factor rasters to a 30 m grid; sample the 396 inventory points; multicollinearity (VIF) |
| `02_spatial_split` | Spatial autocorrelation range; hexagonal block split into training, test and buffer; 5 spatial CV folds |
| `03_train_models` | Tuning and training of SVM, RF, XGBoost and ANN on the spatial folds |
| `04_cnn_feature_order` | 1D-CNN tuning and the input-order search (spatial CV only) |
| `05_evaluate` | Test-set metrics, McNemar tests, lowland analysis, confusion matrices, ROC |
| `05b_seed_ensemble` | Seed-ensemble robustness check (ANN, 1D-CNN) |
| `06_maps_calibration` | Susceptibility maps, class areas, Brier scores, threshold sensitivity |
| `07_agreement_field` | Inter-model agreement map and field validation |
| `08_shap` | SHAP (DeepExplainer) interpretation of the 1D-CNN |

## Environment

Python 3.11; runs used an NVIDIA GPU (CUDA 12.6) with deterministic settings (SHAP runs on CPU).

```bash
conda create -n flood python=3.11
conda activate flood
pip install numpy pandas scipy scikit-learn==1.9.1 xgboost==3.2.0 optuna==5.1.0 shap==0.51.0 \
            rasterio geopandas shapely statsmodels matplotlib seaborn joblib jupyter
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

## Data

The data (flood inventory, conditioning-factor rasters and field-survey records) are not included and are available from the corresponding author on reasonable request. The notebooks expect them in a `Data/` folder next to `notebooks/`.