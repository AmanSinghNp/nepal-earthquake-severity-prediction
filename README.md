# Nepal Earthquake Severity Prediction

A machine learning pipeline for predicting earthquake severity (minor vs major) in Nepal using historical seismic data from USGS and Nepal Seismological Centre (1990-2026).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18158371.svg)](https://doi.org/10.5281/zenodo.18158371)

## 🎯 Project Overview

This project builds a binary classification system to predict whether an earthquake will be **major** (magnitude ≥ 5.0) or **minor** (magnitude < 5.0) based on:
- Depth and location features
- Temporal patterns (cyclic hour/month encoding)
- Rolling historical statistics (seismic activity trends)

### Key Results

| Model | Strategy | Recall | Precision | F1 | Use Case |
|-------|----------|--------|-----------|-----|----------|
| Logistic Regression (Weighted) | **Safety-First** | **100%** | 11% | 0.20 | Emergency alerts |
| Logistic Regression (Unweighted) | **Balanced** | 39% | 19% | **0.22** | Research |

## 📁 Project Structure

```
nepal-earthquake-severity-prediction/
├── data/
│   ├── raw/                      # USGS & NSC earthquake data
│   └── processed/                # Cleaned & feature-engineered data
├── models/
│   ├── model_safety.pkl          # High-recall model (emergency response)
│   └── model_balanced.pkl        # Balanced precision/recall model
├── notebooks/
│   └── nepal_earthquake_classification.ipynb  # Full analysis notebook
├── src/
│   ├── process_data.py           # Feature engineering pipeline
│   ├── train_advanced.py         # Model training with multiple strategies
│   ├── diagnose_leakage.py       # Data quality & leakage diagnostics
│   ├── get_usgs_data.py          # USGS data fetching script
│   └── nsc_scraper.py            # Nepal Seismological Centre scraper
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/AmanSinghNp/nepal-earthquake-severity-prediction.git
cd nepal-earthquake-severity-prediction
pip install -r requirements.txt
```

### 2. Fetch Data (Optional - data included)

```bash
python -m src.get_usgs_data    # Fetch USGS earthquake catalog
python -m src.nsc_scraper      # Scrape Nepal Seismological Centre
```

### 3. Process Data

```bash
python -m src.process_data
```

This generates features including:
- Log-transformed depth
- Lat/Lon offset from mean epicenter
- Cyclic time encoding (month, hour)
- Rolling statistics (7-day, 30-day event counts)

### 4. Train Models

```bash
python -m src.train_advanced
```

This trains multiple models with different strategies:
- **Safety-First**: Maximize recall (catch all major events)
- **Balanced**: Maximize F1 score (balance precision/recall)

## 📊 Features

| Feature | Description |
|---------|-------------|
| `depth_log` | Log-transformed earthquake depth |
| `lat_offset`, `lon_offset` | Position relative to mean epicenter |
| `month_sin`, `month_cos` | Cyclic month encoding |
| `hour_sin`, `hour_cos` | Cyclic hour encoding |
| `rolling_count_7d` | Events in past 7 days (1-day lag) |
| `rolling_count_30d` | Events in past 30 days (1-day lag) |
| `rolling_mean_mag_30d` | Average magnitude (past 30 days) |
| `days_since_last_major` | Days since last major event |

## 🛡️ Data Leakage Prevention

This project implements rigorous leakage prevention:

1. **Temporal Causality**: All rolling features use 1-day minimum lag
2. **Train-Only Imputation**: Missing values imputed only from training data
3. **3-Way Temporal Split**: Train (≤2020), Val (2021-2023), Test (2024+)
4. **Built-in Diagnostics**: `diagnose_leakage.py` checks for common issues

## 📈 Results Interpretation

### Safety-First Model
- **Use when**: Missing a major earthquake is unacceptable
- **Trade-off**: Many false alarms (79% of predictions are false positives)
- **Cost Reduction**: 27% vs no detection system

### Balanced Model
- **Use when**: Need reasonable precision/recall balance
- **Trade-off**: Will miss some major events
- **Best F1**: 0.22

## 📓 Jupyter Notebook

For full analysis with visualizations, see:
```
notebooks/nepal_earthquake_classification.ipynb
```

Includes:
- Exploratory Data Analysis
- Feature Engineering Visualization
- Leakage Diagnostics
- Model Comparison
- Cost-Benefit Analysis

## 📦 Requirements

- Python 3.10+
- pandas, numpy, scikit-learn
- xgboost (optional)
- matplotlib, seaborn (for visualizations)

## 📄 License

MIT License

## 🙏 Acknowledgments

- **USGS Earthquake Catalog**: Primary data source
- **Nepal Seismological Centre**: Additional local data
- Reference notebook methodology for best practices
