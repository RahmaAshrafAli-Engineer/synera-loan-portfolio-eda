<div align="center">

# SYNERA | Loan Portfolio EDA

**Exploratory analysis of the full loan lifecycle: applications, approved loans and repayments**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-FinTech%20%7C%20Credit%20Risk-0B2545)
![Data](https://img.shields.io/badge/Data-Synthetic-1B998B)
![Status](https://img.shields.io/badge/Status-Completed-success)

</div>

> **Synthetic data notice.** Every record in this project is produced by a data generator. Bank names are symbolic labels for generated profiles; no figure here describes the performance of any real bank.

---

## Table of contents
- [Overview](#overview)
- [In two minutes](#in-two-minutes)
- [The loan lifecycle](#the-loan-lifecycle)
- [Key findings](#key-findings)
- [Implications for modelling](#implications-for-modelling)
- [Notebooks](#notebooks)
- [Methods](#methods)
- [Getting started](#getting-started)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [About](#about)

---

## Overview

**SYNERA** is an AI-powered banking intelligence platform built around **Federated Learning**: several banks benefit from shared AI models without exchanging raw customer data. This repository holds my **exploratory data analysis (EDA) of the loan tables** for one simulated bank (*Bank 1, CIB profile*): about **40,000 loans and 1.2 million scheduled instalments**.

The analysis answers four questions:

1. **Who applies** for loans and what do the applications look like?
2. **What is granted,** and at what price and exposure?
3. **How do borrowers repay,** and *when* do loans fail?
4. **Which signals are safe** to predict default, and which would leak the answer?

Every chart is followed by an **Insights** box whose numbers are computed from the data, so the commentary always matches the results.

## In two minutes

| If you only read one thing | Result |
|---|---|
| Overall default rate | **10.4%** (about 1 default per 8.7 good loans) |
| Strongest term effect | Default rises from **4.9%** (12 months) to **26.5%** (60 months) |
| Best engineered feature | Savings-to-loan, single-feature AUC **0.690** (raw amount only 0.597) |
| Simple, explainable baseline | A 5-flag score moves default from **5.2%** to **45.6%** |
| Where losses concentrate | Top 10% of loans hold **49.5%** of defaulted principal |
| Early-warning signal | 3 or more late payments in the first 6 months: **74.8%** later default (vs 3.1% with none) |

## The loan lifecycle

```mermaid
flowchart LR
    A["Application<br/>40,000"] --> B{"Approval"}
    B -->|"100% approved<br/>in this dataset"| C["Loan<br/>1,977M disbursed"]
    C --> D["Repayment schedule<br/>1.2M instalments"]
    D --> E["Paid on time<br/>85.6%"]
    D --> F["Paid late<br/>5.4%"]
    D --> G["Missed<br/>9.0%"]
    G --> H(["DEFAULT<br/>at least one missed instalment"])
```

---

## Key findings

### 1. Loan terms and affordability drive default

| Driver | Default rate, low to high |
|---|---|
| Loan duration | **4.9%** (12 months) to **26.5%** (60 months) |
| Previous late payments | **8.2%** (none) to **35.8%** (3 or more) |
| Debt-to-income band | **7.6%** (no debt) to **29.3%** (DTI above 0.40) |
| Loan-to-annual-income quintile | **5.2%** to **20.1%** |
| Employment status | **6.8%** (retired) to **19.0%** (unemployed) |

Default rate by loan duration:

```text
12 months  ████                     4.9%
18 months  █████                    6.1%
24 months  ███████                  8.0%
36 months  █████████                10.6%
48 months  █████████████            15.1%
60 months  ██████████████████████   26.5%
```

### 2. Engineered affordability ratios beat raw amounts

| Feature (single-feature ROC-AUC, direction-adjusted) | AUC |
|---|---|
| `savings_to_loan` (protective) | **0.690** |
| `lti` (loan-to-annual-income) | **0.655** |
| `loan_duration_months` | 0.647 |
| `requested_loan_amount` (raw) | 0.597 |
| `monthly_income` (raw) | 0.545 |

No single feature separates defaulters cleanly: risk is spread across many moderate signals, which is why combining them matters.

### 3. A transparent five-flag score is a strong baseline

Flags: long term (48+ months), high DTI, repeat late payer, high loan-to-income, less stable job.

```text
0 flags   ███                      5.2%
1 flag    █████                    10.4%
2 flags   ████████                 16.5%
3 flags   █████████████            26.3%
4+ flags  ███████████████████████  45.6%
```

### 4. Losses are concentrated in large, long loans

| Metric | Value |
|---|---|
| Loans / principal disbursed | 40,000 / 1,977M |
| Default rate by count vs by exposure | 10.4% vs **14.2%** |
| Largest 10% of loans: share of principal / of defaulted principal | 33.0% / **49.5%** |
| 48-60 month loans: share of loans / of defaulted principal | 20.9% / **66.3%** |
| Interest-rate variation explained by observable drivers (OLS) | about 31% |

### 5. When and how loans fail

| Observation | Value |
|---|---|
| Payment status of instalments | 85.6% on time, 5.4% late (1-30 days), 9.0% missed |
| Definition of default in the data | At least one **missed** instalment, nothing else |
| Median instalment of the first miss | **#10** |
| Defaults occurring within the first year | **61%** |
| Defaulted loans that ever resume paying | **0%** (absorbing state) |

### 6. Lateness is an early-warning signal

Before their first miss, future defaulters pay late **20.4%** of the time versus **5.3%** for borrowers who never default. Among loans with no missed instalment in the first 6 months, the later default rate by number of late payments:

```text
No late payment     █                        3.1%
1 late payment      ████                     11.6%
2 late payments     ████████████             35.6%
3+ late payments    █████████████████████████ 74.8%
```

The pattern holds within every loan duration. A simple trigger, **2 or more late payments in the first 6 months**, flags 5.4% of loans; 43.4% of them later default and they capture 32.6% of all later defaults.

---

## Implications for modelling

| Finding | What it means |
|---|---|
| **No rejected applications:** every application became a loan | Models learn from approved borrowers only (selection bias); reject-inference or conservative cut-offs are needed before scoring all applicants |
| **Default label comes from the repayment schedule** | Any feature built from repayment data leaks the target |
| `interest_rate_pct`, `monthly_installment`, `late_payments` are decided or observed after approval | Exclude them from application-time models; use them for monitoring and early-warning models |
| **Non-standard DTI:** `existing_debt / (36 x monthly_income)` | Not comparable with usual monthly-payment thresholds |
| **Single vintage:** all loans start in July 2021 | Loan age and calendar time are confounded; avoid calendar features |
| **Imbalanced target** (10.4%) | Use ROC-AUC / PR-AUC, stratified splits and class weights, not accuracy |
| **Losses concentrate in large loans** | Evaluate models both by count and weighted by loan amount |

---

## Notebooks

| # | Notebook | Table analysed | What it covers |
|---|---|---|---|
| 1 | [Loan Applications EDA](notebooks/01_EDA_loan_applications.ipynb) | `loan_applications` (40,000 rows) | Data quality, target imbalance, distributions, engineered ratios, default rate by group, univariate AUC, chi-square and Cramer's V, risk heatmaps, risk-flag ladder, Cohen's d, edge cases |
| 2 | [Loan History EDA](notebooks/02_EDA_loan_history.ipynb) | `loan_history` (40,000 rows) | Consistency checks, annuity-formula verification, pricing vs product catalogue, drivers of interest rate, instalment burden, late payments, portfolio exposure and concentration |
| 3 | [Repayments EDA](notebooks/03_EDA_repayments.ipynb) | `repayments` (1.2M rows) | Schedule integrity, payment timing, loan-age behaviour, hazard and time-to-default, post-default behaviour, money collected vs missed, early-warning signals, borrower behaviour types |

Suggested order: 1, 2, 3 (they refer to each other). The saved outputs and charts are included in the notebooks, so everything can be read on GitHub without running anything.

## Methods

- **Group-level risk analysis** with sample sizes on every bar; heatmap cells with too few loans are hidden.
- **Statistical ranking:** direction-adjusted univariate ROC-AUC, chi-square with Cramer's V, Cohen's d.
- **Exposure-aware analysis:** count-based vs principal-weighted default, concentration curves.
- **Survival-style view of repayment:** hazard curve and cumulative time-to-default.
- **Memory-safe processing** of the 1.2M-row file (typed columns, vectorised flags, no row-wise `apply`).
- **Data-driven commentary:** every Insights box is generated from computed values, so re-running on another bank updates the text.

## Getting started

```bash
git clone https://github.com/YOUR-USERNAME/synera-loan-portfolio-eda.git
cd synera-loan-portfolio-eda
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

**Data.** The dataset is synthetic (about 1.6 GB), produced by the SYNERA team's data generator, and is **not included** in this repository. Place it next to the repository, or inside it, with this layout:

```text
banking_federated_data/
├── banks/
│   ├── bank_1/train/     (loan_applications.csv, loan_history.csv, repayments.csv, ...)
│   └── bank_2 ... bank_4
├── global_test/
└── reference/loan_products.csv
```

The notebooks look for `banking_federated_data/` in the current folder or one level up. Change `BANK_ID` in the first code cell to analyse another bank profile (the analysis here was run on Bank 1, train split).

**Repository structure**

```text
synera-loan-portfolio-eda/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    ├── 01_EDA_loan_applications.ipynb
    ├── 02_EDA_loan_history.ipynb
    └── 03_EDA_repayments.ipynb
```

## Limitations

- **Synthetic data:** relationships reflect the generator's assumptions (for example, how default depends on income and debt) and are not evidence about real borrowers.
- **One bank profile, train split:** other banks were not analysed here.
- **Single vintage and no recoveries:** loans start in one month and defaults never cure, which simplifies real portfolios.
- **Descriptive analysis:** associations are reported, not causal effects.

## Roadmap

- [ ] Application-time default model using only leakage-safe features
- [ ] Early-warning model scoring loans after the first *k* instalments
- [ ] Survival model for time-to-default
- [ ] Repeat the analysis on Banks 2-4 and compare distributions (the Non-IID setting that motivates Federated Learning)

## About

### The project
**SYNERA - Federated Banking Intelligence System** is a team project in AI and FinTech. It combines customer segmentation, personalised loan recommendation and Federated Learning so that banks can learn from shared patterns without exchanging raw customer data. This repository documents the loan-portfolio analysis behind the risk side of the system: which signals drive default, which columns are safe to model on, and where early-warning signals appear.

### My role
**AI Lead & AI Developer, Team Leader.** My contributions include the customer segmentation model (K-Means, built on the Bank 1 profile) and the loan-portfolio EDA in this repository.

### Skills demonstrated
- Exploratory data analysis and storytelling with data, backed by statistical testing (ROC-AUC, chi-square, Cramer's V, Cohen's d)
- Credit-risk reasoning: target leakage, selection bias, exposure-aware evaluation, early-warning design
- Feature engineering from business logic (affordability ratios, risk flags)
- Large-file handling (1.2M rows) and reproducible, well-documented notebooks

### Related work
My other SYNERA repositories (customer and financial-profile analysis, transaction analysis, customer segmentation) are available on my GitHub profile.

### Contact
**Rahma Ashraf Ali Faragallah**  

[LinkedIn]([https://www.linkedin.com/in/YOUR-LINKEDIN](https://www.linkedin.com/in/rahma-faragallah-22b132321/)) | [GitHub]([https://github.com/YOUR-USERNAME](https://github.com/RahmaAshrafAli-Engineer))
