# Machine Learning-Driven Gas Sensor Analysis for Ammonia Detection
# Physics-Informed ML for Ammonia Gas Sensing

A Julia pipeline for automated electrical feature extraction, Langmuir adsorption fitting, and supervised machine learning to predict ammonia ($\text{NH}_3$) concentrations from FET-based gas sensor $I\text{–}V$ characteristics.

## Pipeline Overview
1. **Signal Processing & Feature Extraction:** Automated parsing of transfer characteristics ($I_{\text{ds}}$ vs. $V_{\text{gs}}$) to extract key physical descriptors: $I_{\text{on}}$, $I_{\text{off}}$, threshold voltage ($V_{\text{th}}$), transconductance ($g_m$), Subthreshold Swing ($SS$), and carrier mobility ($\mu$).
2. **Physics-Based Langmuir Fitting:** Non-linear least squares (`LsqFit.jl`) fitting of surface coverage isotherms to estimate adsorption equilibrium constants ($K$) and saturation current ($I_{\max}$).
3. **Operative Region Clustering:** Unsupervised $k$-means clustering to segment device operating regimes.
4. **Supervised ML & LOCO Validation:** Concentration prediction ($\text{ppm}$) comparing Random Forest (`DecisionTree.jl`) and Linear Regression (`GLM.jl`) using **Leave-One-Concentration-Out (LOCO)** cross-validation alongside repeated 80/20 splits.

## Dependencies
- **Julia** (v1.9+)
- Packages: `DataFrames`, `CSV`, `XLSX`, `Plots`, `LsqFit`, `Clustering`, `Statistics`, `DecisionTree`, `Random`, `GLM`, `StatsModels`
