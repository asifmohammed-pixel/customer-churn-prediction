# Customer Churn Prediction

Predicts which telecom customers are likely to cancel, from demographics, service usage and engagement.

## Results (test set of 1,318 unseen customers)

| Metric | Score |
|---|---|
| ROC AUC | **0.927** |
| PR AUC | 0.855 |
| Accuracy | 85.4% |
| Precision (churn) | 0.74 |
| Recall (churn) | 0.74 |

Final model: **Gradient Boosting** (`HistGradientBoostingClassifier`), decision threshold 0.36.

## Dataset
- **Source:** [Maven Analytics - Telecom Customer Churn](https://mavenanalytics.io/data-playground/telecom-customer-churn)
- 7,043 customers of a California telecom company, Q2 2022, 38 columns
- Dataset file is not included in this repository. Download it from the source above and place it at `data/telecom_customer_churn.csv` before running the notebook.

## Method
1. **Cleaning**
   - Filled "structural" blanks with their meaning (no internet, no phone, no offer) instead of dropping rows
   - Set 120 negative monthly charges to missing; imputed with the training median
   - Checked duplicates (none) and outliers (IQR rule; plausible values kept)
2. **Target:** Churned (1) vs Stayed (0), 6,589 customers, 28.4% churn. The 454 newly `Joined` customers have no outcome yet and are left out.
3. **Leakage control:** `Churn Category` and `Churn Reason` are excluded because they are known only after a customer leaves. ID and location columns are also excluded.
4. **Feature engineering:** add-on count, average charge per tenure month, long distance share, referral / dependent / refund / extra-data flags, month-to-month flag
5. **Model selection:** stratified 80/20 split, then 5-fold cross-validated grid search on the training data, ranked by ROC AUC. All preprocessing is inside a scikit-learn `Pipeline`.
6. **Threshold:** chosen on out-of-fold training predictions (best F1)

| Model | CV ROC AUC | CV F1 (at 0.50) |
|---|---|---|
| Gradient Boosting | 0.937 Â± 0.005 | 0.775 |
| Random Forest | 0.928 Â± 0.010 | 0.752 |
| Logistic Regression | 0.918 Â± 0.010 | 0.747 |
| Decision Tree | 0.910 Â± 0.005 | 0.726 |
| Baseline | 0.500 | 0.000 |

## Charts
![Churn by segment](reports/figures/01_churn_by_segment.png)
![Churn by service](reports/figures/02_churn_by_service.png)
![Distributions](reports/figures/03_distributions.png)
![Churn reasons](reports/figures/04_churn_reasons.png)
![ROC and PR curves](reports/figures/05_roc_pr_curves.png)
![Confusion matrix](reports/figures/06_confusion_matrix.png)
![Feature importance](reports/figures/07_feature_importance.png)
![Gains curve](reports/figures/08_gains_curve.png)

## Key insights
- **Contract type matters most.** Month-to-month customers churn at 52%, one-year at 11%, two-year at 3%.
- **The first six months are the danger period:** 77% churn, against 10% after four years.
- **Referrals signal loyalty, but not in a straight line.** Customers with 2+ referrals churn at 6%; those with none at 36%, and those with exactly one at 47%.
- **Fiber optic customers churn most** (42%, against 20% for DSL).
- **Support and security go with lower churn.** Among internet users, those without Premium Tech Support churn at about 45%, those with it at about 16%.
- **Competitors are the top stated reason** (45% of churners).
- **Targeting works:** contacting the riskiest 20% of customers reaches 58% of churners; 30% reaches 77%.

These are associations in one quarter of data, not proof that changing a service will change churn.

## Suggested actions
1. Offer month-to-month customers an incentive to move to a yearly contract (test it on a small group first).
2. Add a structured check-in during the first six months.
3. Review fiber optic pricing and service quality against competitors.
4. Trial bundled tech support / online security.
5. Give the retention team `reports/at_risk_customers.csv`, starting from the top.

## Limitations
- **Not suitable for brand-new customers.** Stayed customers all have at least 4 months of tenure, so the model flags 444 of 454 new joiners as at risk.
- One quarter from one company; test-set scores may not carry over to other periods.
- The engineered features did **not** improve the final model (CV AUC 0.9367 with, 0.9375 without). Tree models already capture these interactions; the columns are kept for readability and as a documented experiment.
- Probabilities are not separately calibrated.

## Run it (VS Code)
Requires Python 3.10+ and the VS Code **Python** and **Jupyter** extensions.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
Open `notebooks/churn_analysis.ipynb`, choose the `.venv` kernel and click **Run All** (1-3 minutes). Then:
```bash
python src/predict.py path/to/your_customers.csv
```

## Project structure
```
data/        place downloaded dataset and your prediction CSV here (not included)
notebooks/   churn_analysis.ipynb (full analysis)
src/         churn.py (cleaning, features, pipeline), predict.py
reports/     figures, metrics, model comparison, at-risk list
models/      saved trained model (included: churn_model.joblib)
```


