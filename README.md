# Financial Market Prediction Pipeline

End-to-end multimodal machine learning pipeline developed in a 4-person team to forecast **one-week-ahead stock price direction (`t+1`)** across **110 companies (top 10 per GICS sector, 2021–2026)** by integrating:

- **Market prices & technical indicators** (Yahoo Finance, aggregated to `WeekEndingFriday`)
- **Point-in-time company fundamentals** (Financial Modeling Prep quarterly statements & ratios)
- **Financial news & NLP signals** (268,605 Alpaca articles scored with Hugging Face **FinBERT** and **RoBERTa**)
- **Sector-level ML & Deep Learning benchmarks** (Lasso Logistic, Logistic Regression, Random Forest, XGBoost, PyTorch MLP vs. Null / Always-Up / Always-Down baselines)

> **Branch note**: The untouched original university-submission snapshot is preserved on branch [`archive/original-team-version`](../../tree/archive/original-team-version). `main` adds a leak-free validation-selected evaluation runner, selection-bias & calibration diagnostics, CLI sector filtering, automated unit tests, and visual reporting without altering saved model artifacts.

---

## Multimodal Data & Engineering Highlights

- **Survivorship- and look-ahead-aware universe**: Top 10 companies per GICS sector ranked by historical market capitalization as of **2021-01-04** (`11 sectors × 10 tickers = 110 firms`), excluding the 2020 COVID shock.
- **News quality recovery at scale**: Out of **268,605** raw Alpaca articles, **45.9% (123,378)** had empty summaries and **11,440** had truncated/low-quality text; deterministic headline fallback and persistent FinBERT caching recovered 100% coverage for weekly NLP aggregation.
- **Strict temporal split (zero random shuffling)**:
  - **Train**: `2021–2024` (with ticker/year-stratified class balancing on training folds only)
  - **Validation**: `2025` (hyperparameter tuning & model selection)
  - **Out-of-Sample Test**: `2026` (`n = 870` company-week observations across 11 sectors)

![Apple Market and News Dashboard](src/7.visualizationsForSlides/outputs/aapl_market_news_dashboard.png)

![News Summary Quality Recovery](src/7.visualizationsForSlides/outputs/news_summary_quality_story.png)

![Sector Distribution Before and After Cleaning](src/7.visualizationsForSlides/outputs/sector_distribution_before_after_modeling.png)

---

## Out-of-Sample Evaluation (2026) & Selection-Bias Audit

A key methodological upgrade in `src/6.evaluation/evaluate_all_sectors.py` replaces test-set model picking with **strict validation-based model selection (2025)**, eliminating data snooping and exposing both regime shift and probability miscalibration across the 11 GICS sectors.

### Validation-Selected Results per Sector (`n = 870` test observations)

| GICS Sector | Selected Model (Val 2025) | Val Acc (2025) | Test Acc (2026) | 95% CI | Null Baseline | Δ vs. Null | Saved-Pred ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Financial Services** | `neural_network` | 60.7% | **55.2%** | `[44.7%, 65.6%]` | 43.7% | **+11.5 pp** | 0.557 |
| **Technology** | `neural_network` | 55.2% | **53.8%** | `[45.3%, 62.3%]` | 46.2% | **+7.6 pp** | 0.559 |
| **Real Estate** | `neural_network` | 61.8% | 43.5% | `[23.2%, 63.7%]` | 39.1% | **+4.3 pp** | 0.587 |
| **Healthcare** | `neural_network` | 58.7% | **59.1%** | `[50.1%, 68.1%]` | 55.7% | **+3.5 pp** | 0.545 |
| **Consumer Cyclical** | `neural_network` | 57.2% | 47.8% | `[38.6%, 57.0%]` | 45.1% | **+2.7 pp** | 0.519 |
| **Industrials** | `neural_network` | 56.1% | **58.8%** | `[48.4%, 69.3%]` | 57.6% | **+1.2 pp** | 0.570 |
| Communication Services | `xgboost` | 56.8% | 44.3% | `[34.9%, 53.8%]` | 46.2% | -1.9 pp | 0.488 |
| Basic Materials | `neural_network` | 63.4% | 44.1% | `[31.4%, 56.7%]` | 62.7% | -18.6 pp | 0.436 |
| Consumer Defensive | `neural_network` | 55.9% | 44.8% | `[32.0%, 57.6%]` | 65.5% | -20.7 pp | 0.597 |
| Utilities | `neural_network` | 67.9% | 39.1% | `[19.2%, 59.1%]` | 60.9% | -21.7 pp | 0.373 |
| Energy | `neural_network` | 64.5% | 24.6% | `[14.5%, 34.8%]` | 79.7% | -55.1 pp | **0.696** |

![Sector Performance Benchmark](reports/figures/01_sector_performance_benchmark.png)

![Model x Sector Validation and Test Heatmaps](reports/figures/02_model_sector_heatmap.png)

![Selection Bias Audit and Confidence Calibration](reports/figures/03_selection_bias_and_confidence.png)

### Key Quantitative Takeaways

1. **Out-of-sample edge in liquid growth & financial sectors**: Validation-selected models beat the `null_model` baseline in **6 of 11 sectors**, led by Financial Services (`+11.5 pp`), Technology (`+7.6 pp`), Healthcare (`59.1%` acc, `F1 = 0.697`), and Industrials (`58.8%` acc, `F1 = 0.679`).
2. **Prior shift vs. ranking power (Energy case study)**: In 2026, Energy experienced an extreme upward drift (`79.7%` up-weeks). Models trained on class-balanced 2021–2024 data suffered severe threshold mismatch (`24.6%–31.9%` accuracy), yet still achieved **`0.696` ROC-AUC** and **`57.3%` balanced accuracy** — proving signal existed in probability ranking even when the fixed `0.50` cutoff failed.
3. **Quantifying test-set selection bias**: Choosing each sector's winner by test accuracy instead of validation accuracy inflates pooled accuracy by **`+4.02 pp`** (`52.99%` oracle vs. `48.97%` strict validation-selected across `n = 870`).
4. **Overconfidence under regime shift**: Realized accuracy decreases monotonically as raw predicted confidence rises (`53.0%` at `p >= 0.50` → `37.5%` at `p >= 0.60`), demonstrating that post-hoc calibration (Platt/isotonic scaling) and regime conditioning are required before position sizing.

---

## Repository Structure

```text
FinancialMarketPredictionModel/
├── data/
│   ├── dataExtraction/                 # Enterprises, weekly prices, fundamentals, merged panel
│   ├── newsExtraction/                 # Alpaca articles, FinBERT cache, weekly NLP features, Granger tables
│   └── modeling/                       # Final cleaned modeling panel (modeling.csv)
├── src/
│   ├── config.py                       # Centralized project paths
│   ├── 1.dataExtraction/               # Universe selection, Yahoo Finance & FMP fundamentals ETL
│   ├── 2.newsExtraction/               # Alpaca news maintenance, FinBERT/RoBERTa scoring & weekly aggregation
│   ├── 3.modeling_news/                # Standalone NLP benchmarks & VAR/Granger causality analysis
│   ├── 4.modeling/                     # Temporal splitters & sector-level classical/DL orchestrator
│   ├── 5.relationalDatabase/           # PostgreSQL relational schema, ER diagram & catalog loader
│   ├── 6.evaluation/                   # Unified validation-based evaluation (`evaluate_all_sectors.py`) + sector outputs
│   └── 7.visualizationsForSlides/      # Exploratory & presentation dashboards
├── reports/
│   ├── figures/                        # Generated cross-sector evaluation & calibration figures
│   ├── business_understanding.md
│   ├── data_understanding.md
│   ├── data_preparation.md
│   ├── modeling.md
│   ├── evaluation.md
│   └── project_code_guide.md
├── tests/
│   └── test_pipeline.py                # Automated tests (temporal splits, anti-leakage, val-based selection)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS
pip install -r requirements.txt
```

### 2. Run Unified Cross-Sector Evaluation & Figures (Fast — uses saved artifacts)

```bash
python src/6.evaluation/evaluate_all_sectors.py
```

Generates `best_models_summary_validation.csv`, `model_sector_matrix.csv`, `out_of_sample_diagnostics.csv`, and all PNG charts in `reports/figures/` in a few seconds without retraining.

### 3. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Re-run Heavy Pipeline Stages (Optional)

Requires environment variables `FMP_API_KEY`, `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and locally cached Hugging Face models (`ProsusAI/finbert`, `SamLowe/roberta-base-go_emotions`):

```bash
# Prices & fundamentals
python src/1.dataExtraction/rundataExtraction.py

# Full data + news + NLP weekly aggregation
python src/2.newsExtraction/runFullPipeline.py

# Train & evaluate classical/DL models for a specific sector (e.g., 10 = Technology)
python src/4.modeling/run_all_classic_models.py --sector 10 --selection-metric validation_accuracy
```

---

## Limitations & Next Steps

- **Weekly panel missingness**: Strict complete-case dropping removes `41.1%` of raw company-week rows (`12,446` rows), disproportionately affecting lower-news-coverage sectors (`Utilities`, `Real Estate`).
- **Next steps**: Expanding-window rolling retraining across 2025–2026, post-hoc probability calibration (Platt/isotonic), regime-aware thresholding, and transaction-cost-adjusted long/short portfolio backtesting.
