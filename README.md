# Friendly Fraud Detection with Machine Learning, Deep Learning and Causal Inference

MSc Data Science dissertation project 

**Friendly fraud** happens when a real cardholder makes a purchase and later disputes it as unauthorised. Because the buyer is the genuine customer, it is difficult to detect than stolen-card fraud.
This project asks three questions:

1. Which transaction features separate friendly fraud from legitimate payments?
2. Which ML and deep learning models detect it best, and how do they perform at a **realistic fraud rate**?
3. Which features have a **causal** effect on friendly fraud, not just a correlation?

**Tools:** Python · pandas · SciPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · TensorFlow/Keras · mlxtend · DoWhy · NetworkX · Matplotlib · Google Colab

\---

## Key findings

|Area|Finding|
|-|-|
|Strongest signals|Friendly fraud has much higher **IP risk score** (mean 54.9 vs 21.0) and **transaction velocity** (3.9 vs 1.0 transactions per hour)|
|Device|Transactions from an **unknown device** have a fraud rate \~11× higher than known devices (0.954% vs 0.088%)|
|Best ML model|**XGBoost**: F1 0.793 and PR-AUC 0.867 on the sampled test set|
|Best DL model|**DNN**: F1 0.764 and PR-AUC 0.862 on the sampled test set|
|Realistic test|At a real fraud rate of 0.175%, XGBoost precision drops from 0.794 to 0.141 (F1 0.240), while ROC-AUC stays at 0.99|
|Causal effects|High velocity (ATE +0.437) and high IP risk (ATE +0.278) have the largest causal effect; a known device lowers fraud (ATE −0.138)|

**Main takeaway:** ROC-AUC alone hides how a fraud model will behave in production. Testing on a sampled set and a realistic set side by side shows that precision collapses when fraud is rare, so PR-AUC and precision should drive model choice.

\---

## Method

```
Raw transactions
   │  keep legitimate + friendly fraud only
   ▼
1. Exploratory data analysis ── distributions, fraud rate by category
2. Statistical tests ────────── Mann–Whitney U, Chi-square, effect sizes
3. Association rule mining ──── Apriori rules that lead to fraud
4. ML models (8) ────────────── SMOTE on train only, StandardScaler
5. Deep learning models (5) ─── same split, seeds fixed
6. Dual test set evaluation ─── sampled vs realistic (0.175%) fraud rate
7. Causal inference ─────────── causal graph, propensity score matching, ATE (DoWhy)
8. Feature importance ───────── XGBoost gain vs DNN permutation importance
```

### 1\. Exploratory data analysis

Summary statistics for 8 numerical and 7 categorical features, distributions by label, and fraud rate by merchant category, device type, country, card presence, 2FA and weekend.

### 2\. Statistical tests

* **Mann–Whitney U** (numerical features, with rank-biserial effect size): IP risk score (r = 0.871) and velocity (r = 0.818) have very large effects. Time since last transaction, account age and credit limit are **not** significant.
* **Chi-square with Cramér's V** (categorical features): device known has the strongest link. Weekend is **not** significant (p = 0.338).

### 3\. Association rule mining (Apriori)

Numerical features were binned and combined with categorical features into "baskets". Top rules leading to fraud:

|Pattern|Confidence|Lift|
|-|-|-|
|Crypto merchant + high velocity|0.862|22.2|
|High amount-vs-average ratio + high velocity|0.817|21.1|
|Money transfer merchant + high velocity|0.776|20.0|
|High IP risk + high ratio|0.771|19.9|

### 4–6. Models and dual test set evaluation

* Data: all friendly fraud cases + 50,000 legitimate transactions, split 75/25 (stratified).
* **SMOTE** (ratio 0.5) applied to the **training set only**, to avoid leakage.
* **Sampled test set:** the normal 25% hold-out.
* **Realistic test set:** the same fraud cases plus extra unseen legitimate transactions, so fraud is **0.175%**, close to real card data.

**Machine learning (8 models)**

|Model|F1 (sampled)|PR-AUC (sampled)|Precision (realistic)|F1 (realistic)|PR-AUC (realistic)|
|-|-|-|-|-|-|
|**XGBoost**|**0.793**|0.867|**0.141**|**0.240**|**0.498**|
|Random Forest|0.785|0.846|0.124|0.215|0.302|
|Gradient Boosting|0.751|**0.872**|0.085|0.155|0.445|
|MLP|0.727|0.811|0.088|0.157|0.411|
|Logistic Regression|0.678|0.826|0.060|0.112|0.451|
|Decision Tree|0.666|0.459|0.066|0.121|0.051|
|KNN|0.583|0.531|0.046|0.087|0.075|
|Naive Bayes|0.509|0.492|0.029|0.056|0.054|

**Deep learning (5 architectures)**

|Model|F1 (sampled)|PR-AUC (sampled)|F1 (realistic)|PR-AUC (realistic)|
|-|-|-|-|-|
|**DNN**|**0.764**|**0.862**|**0.173**|**0.497**|
|BiLSTM|0.674|0.761|0.127|0.264|
|LSTM|0.630|0.694|0.101|0.188|
|GRU|0.414|0.402|0.046|0.050|
|1D-CNN|0.305|0.265|0.028|0.029|

Sequence models (LSTM, GRU, CNN) do not help here because each transaction is a single row, not a time sequence. A simple DNN works best.

### 7\. Causal inference

A causal graph (DAG) links 10 binary "treatments" to the outcome, with the other features as confounders. For each treatment, **propensity score matching** balances the confounders (checked with standardised mean difference, SMD), then **DoWhy** estimates the average treatment effect (ATE).

|Treatment|ATE|Max SMD after matching|
|-|-|-|
|High velocity|**+0.437**|0.182|
|High IP risk|**+0.278**|0.175|
|Known device|**−0.138**|0.043|
|High amount-vs-average ratio|−0.075|0.151|
|High amount|+0.048|0.170|
|Foreign transaction|+0.043|0.141|
|Night time|+0.020|0.029|
|Card present|−0.013|0.160|
|Digital device|+0.013|0.021|
|2FA enabled|−0.010|0.018|

`merchant\_country` was removed as a confounder for the foreign-transaction treatment, because it almost defines that treatment and made balance worse (max SMD 3.85 → 0.14 after removing it).

> ATEs are estimated on the 50k-legitimate sample, where fraud is much more common than in real data, so they show \*\*direction and relative size\*\*, not real-world probabilities.

### 8\. Feature importance

|Rank|XGBoost (gain)|DNN (permutation, average of 3 runs)|
|-|-|-|
|1|IP risk score 34.0%|IP risk score 62.2%|
|2|Device known 22.3%|Velocity 1h 23.1%|
|3|Velocity 1h 14.8%|Foreign transaction 5.2%|
|4|Foreign transaction 8.5%|Device known 4.1%|

Both models agree with the statistical tests and the causal analysis: **IP risk, velocity and device recognition** are the core signals.

\---

## Reproducibility

* Fixed seeds (`random\_state=42`, `PYTHONHASHSEED`, TensorFlow op determinism).
* SMOTE and scaling are fitted on the training data only.
* The same split is reused for all ML and deep learning models.

## How to run

1. Open `friendlyfraudresearchanalysis.ipynb` in **Google Colab** (or Jupyter).
2. Upload the dataset as `/content/sample\_data/transactions.csv`. (from Kaggle: https://www.kaggle.com/datasets/hamziai/1m-synthetic-fraud-labeled-bank-transactions) 
3. Install the extra packages if needed:

```bash
   pip install xgboost imbalanced-learn mlxtend dowhy tensorflow networkx
   ```

4. Run the cells in order.

