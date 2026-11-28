<div align="center">

# SYNERA | Loan Portfolio EDA

### From Loan Applications to Repayment Behaviour

**An End-to-End Exploratory Analysis of a Synthetic Federated Banking Portfolio**

[![Python](https://img.shields.io/badge/Python-Data_Analysis-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
![FinTech](https://img.shields.io/badge/Domain-FinTech%20%7C%20Credit%20Risk-2563EB)
![Synthetic Data](https://img.shields.io/badge/Data-Synthetic-orange)
![Bank](https://img.shields.io/badge/Bank%201-CIB%20Simulated%20Profile-0A7B83)

**Rahma Ashraf Ali Faragallah**

AI Lead & AI Developer | Team Leader

[GitHub](https://github.com/RahmaAshrafAli-Engineer) •
[LinkedIn](https://www.linkedin.com/in/rahma-faragallah-22b132321/)

</div>

---

> [!IMPORTANT]
> **Synthetic Data Notice**
>
> This repository analyses a fully synthetic banking dataset developed for SYNERA – Federated Banking Intelligence System.
>
> The system simulates four banks with deliberately different customer populations (non-IID distributions):
>
> - Bank 1: CIB simulated profile
> - Bank 2: NBE simulated profile
> - Bank 3: Banque Misr simulated profile
> - Bank 4: Banque du Caire simulated profile
>
> These names are symbolic labels used within the simulation. The data does not originate from these financial institutions and does not represent their actual customers, transactions, or credit portfolios.
>
> All findings are descriptive results from synthetic data and should not be interpreted as real-world banking statistics.

---

## Table of Contents

- [Overview](#overview)
- [In Two Minutes](#in-two-minutes)
- [Loan Lifecycle](#loan-lifecycle)
- [Key Findings](#key-findings)
  - [1. Portfolio Default Risk](#1-portfolio-default-risk-is-not-uniform)
  - [2. Borrower Characteristics](#2-borrower-characteristics-reveal-distinct-risk-patterns)
  - [3. Combined Risk Indicators](#3-combined-risk-flags-provide-stronger-separation)
  - [4. Financial Exposure](#4-default-risk-and-financial-exposure-are-different)
  - [5. Repayment Behaviour](#5-repayment-behaviour-reveals-when-default-emerges)
  - [6. Early-Warning Signals](#6-early-repayment-behaviour-provides-actionable-early-warning-signals)
- [Implications for Modelling](#implications-for-modelling)
- [Repository Structure](#repository-structure)
- [Notebooks](#notebooks)
- [Methods](#methods)
- [Getting Started](#getting-started)
- [Data Definitions](#data-definitions)
- [Data Quality and Modelling Considerations](#data-quality-and-modelling-considerations)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [About](#about)
- [Contact](#contact)

---

# Overview

**SYNERA | Loan Portfolio EDA** is an exploratory data analysis project examining the complete loan lifecycle, from application characteristics and approved loan terms to scheduled repayments and borrower payment behaviour.

It is part of **SYNERA – Federated Banking Intelligence System**, a team project at the intersection of Artificial Intelligence and Financial Technology.

The broader system combines:

- Customer segmentation.
- Personalised loan recommendations.
- Federated Learning across multiple simulated banks.
- Shared learning from distributed patterns without exchanging raw customer data.

### Scope of This Repository

This repository focuses exclusively on:

| Attribute | Description |
|---|---|
| Project | SYNERA |
| Bank | Bank 1 |
| Simulated identity | CIB |
| Data type | Synthetic |
| Dataset split | Training only |
| Applications | 40,000 |
| Approved loans | 40,000 |
| Repayment records | 1,213,446 |

**Bank 1 represents a simulated CIB profile within SYNERA. It is not actual CIB customer or banking data.**

### Four Questions This Analysis Answers

**1. Who is more likely to default?**

How do loan duration, income, debt, savings, employment and previous late payments relate to default?

**2. Which financial characteristics matter most?**

Do engineered financial ratios provide better risk separation than raw monetary amounts?

**3. Where is the portfolio financially exposed?**

Does the distribution of defaults by loan count reflect the actual distribution of defaulted principal?

**4. When does repayment behaviour reveal future default?**

Can early payment delays provide warning signals before a borrower misses an instalment?

The objective is to identify meaningful relationships, investigate financial exposure, validate data consistency and establish a defensible foundation for subsequent machine-learning models.

---

# In Two Minutes

The following results summarise the main findings from the Bank 1 training dataset.

| Metric | Verified Result |
|---|---:|
| Loan applications | 40,000 |
| Approved loans | 40,000 |
| Scheduled instalments | 1,213,446 |
| Disbursed principal | 1,977.4M |
| Scheduled interest | 439.1M |
| Default rate | **10.4%** |
| Defaulted loans | 4,142 |
| On-time instalments | 85.6% |
| Late instalments | 5.4% |
| Missed instalments | 9.0% |
| Scheduled money never received | 10.7% |
| Top 10% largest loans' share of principal | 33.0% |
| Top 10% largest loans' share of defaulted principal | 49.5% |
| Defaults occurring within the first year | 61% |

### Five Important Takeaways

1. **Duration matters:** Default reaches 26.5% for 60-month loans compared with 4.9% for 12-month loans.

2. **Financial ratios matter:** Savings-to-loan achieves a direction-adjusted ROC-AUC of 0.690, compared with 0.545 for monthly income.

3. **Risk factors compound:** Loans with four or more risk flags have a 45.6% default rate.

4. **Financial exposure is concentrated:** Default represents 10.4% of loans by count but 14.2% by principal.

5. **Early repayment behaviour is informative:** Borrowers with three or more late payments during their first six instalments have a subsequent default rate of 74.8%, among loans without an early missed instalment.

---

# Loan Lifecycle

The analysis follows the complete lifecycle represented in the dataset.

```mermaid
flowchart TD
    A["Loan Applications<br/>40,000"] --> B["Approval<br/>100% approved"]
    B --> C["Approved Loans<br/>40,000"]
    C --> D["Repayment Schedule<br/>1,213,446 instalments"]
    D --> E["On Time<br/>85.6%"]
    D --> F["Late<br/>5.4%"]
    D --> G["Missed<br/>9.0%"]
    G --> H["Default<br/>At least one missed instalment"]
    E --> I["Repayment Behaviour Analysis"]
    F --> I
    G --> I
    H --> J["Time-to-Default<br/>Early-Warning Analysis"]
```

### Analytical Scope

| Lifecycle Stage | Dataset | Main Objective |
|---|---|---|
| Application | loan_applications | Understand borrower characteristics and application-time risk |
| Approved loan | loan_history | Investigate loan terms, pricing and exposure |
| Repayment | repayments | Examine payment timing and borrower behaviour |
| Default | Derived from repayments | Identify and analyse missed-payment outcomes |

> [!NOTE]
> Every application in this synthetic dataset became a loan. There are no rejected applications. Therefore, the analysis describes approved borrowers only and cannot establish how rejected applicants would have behaved if approved.

---

# Key Findings

## 1. Portfolio Default Risk Is Not Uniform

The dataset contains:

- 40,000 loans.
- 4,142 defaulted loans.
- A default rate of **10.4%**.

This corresponds to approximately one defaulted loan for every 8.7 good loans.

### Default Rate by Loan Duration

| Duration | Default Rate |
|---|---:|
| 12 months | 4.9% |
| 18 months | 6.1% |
| 24 months | 8.0% |
| 36 months | 10.6% |
| 48 months | 15.1% |
| 60 months | 26.5% |

**Visual Comparison**

```text
Default Rate by Loan Duration

12 months | █████                       4.9%
18 months | ██████                      6.1%
24 months | ████████                    8.0%
36 months | ███████████                10.6%
48 months | ███████████████            15.1%
60 months | ███████████████████████████ 26.5%
```

The observed default rate increases progressively with loan duration.

The difference between 12-month and 60-month loans is substantial.

**Why it matters:**

Loan duration should be considered in portfolio-risk analysis. However, this descriptive relationship does not establish that longer duration independently causes default.

---

## 2. Borrower Characteristics Reveal Distinct Risk Patterns

Several borrower characteristics show meaningful differences in observed default rates.

### Previous Late Payments

| Previous Late Payments | Default Rate |
|---|---:|
| None | 8.2% |
| 3 or more | 35.8% |

Borrowers with previous late payments exhibit substantially higher default rates.

### Debt-to-Income Ratio

| DTI Category | Default Rate |
|---|---:|
| No debt | 7.6% |
| DTI above 0.40 | 29.3% |

Existing debt is an important dimension when investigating repayment capacity.

### Loan-to-Annual-Income Quintiles

Default rates range from:

- Lowest quintile: 5.2%.
- Highest quintile: 20.1%.

This highlights the importance of evaluating borrowing relative to financial capacity rather than considering requested amounts in isolation.

### Employment Status

| Employment Category | Default Rate |
|---|---:|
| Retired | 6.8% |
| Unemployed | 19.0% |

Retired borrowers have the lowest observed default rate, while unemployed borrowers have the highest.

### Single-Feature Discriminative Power

Direction-adjusted ROC-AUC:

| Feature | ROC-AUC | Interpretation |
|---|---:|---|
| Savings-to-loan | **0.690** | Protective |
| Loan-to-income | 0.655 | Risk-related |
| Duration | 0.647 | Risk-related |
| Requested amount | 0.597 | Risk-related |
| Monthly income | 0.545 | Limited individual separation |

**Key discovery:** Engineered financial ratios outperform raw amounts in this analysis.

Savings relative to the requested loan amount provides more individual discriminatory information than monthly income alone.

This supports domain-informed feature engineering for subsequent credit-risk modelling.

---

## 3. Combined Risk Flags Provide Stronger Separation

A five-flag risk ladder was constructed using the following conditions.

| Risk Flag | Condition |
|---|---|
| Long duration | Loan duration of 48 months or more |
| Higher debt | DTI above 0.20 |
| Previous payment issues | 2 or more previous late payments |
| High borrowing relative to income | Loan-to-income above 0.65 |
| Less stable employment | Less stable job category |

### Default Rate by Number of Risk Flags

| Number of Flags | Default Rate |
|---|---:|
| 0 | 5.2% |
| 1 | 10.4% |
| 2 | 16.5% |
| 3 | 26.3% |
| 4+ | 45.6% |

**Visual Comparison**

```text
Default Rate by Risk Flags

0 flags | █████                         5.2%
1 flag  | ██████████                   10.4%
2 flags | █████████████████            16.5%
3 flags | ██████████████████████████   26.3%
4+      | ██████████████████████████████████████████████ 45.6%
```

The observed default rate increases as more risk flags accumulate.

Potential applications include:

- Exploratory borrower segmentation.
- Risk-stratification analysis.
- Feature engineering.
- Interpretable baseline risk rules.
- Identification of potentially high-risk groups.

This is a descriptive risk ladder, not a calibrated probability model or validated credit-scoring system.

---

## 4. Default Risk and Financial Exposure Are Different

A key portfolio-management insight is that default rates by borrower count do not fully describe financial exposure.

### Count-Weighted vs Amount-Weighted Default

| Measure | Result |
|---|---:|
| Default rate by loan count | 10.4% |
| Default rate by principal | **14.2%** |

Defaulted loans account for a larger share of portfolio principal than their share of total loan count.

### Principal Concentration

The top 10% largest loans represent:

- 33.0% of total principal.
- 49.5% of defaulted principal.

### Long-Duration Exposure

Loans with durations of 48–60 months represent:

- 20.9% of total loans.
- 66.3% of defaulted principal.

### Additional Financial Findings

| Finding | Result |
|---|---:|
| Defaulted loans' share of scheduled interest | 20.6% |
| Variation in interest rate explained by observable drivers | Approximately 31% (R²) |
| Borrowers paying more than 30% of income on one loan | 10.4% |
| Default rate across instalment-burden bands | 4.9% to 47.8% |

The analysis also verifies that monthly instalments follow the standard annuity formula in 100% of loans.

**Why it matters:**

A portfolio may appear relatively healthy when measured by the percentage of borrowers in default while carrying substantially higher financial exposure.

Future reporting should therefore evaluate both loan-level counts and principal-weighted exposure.

---

## 5. Repayment Behaviour Reveals When Default Emerges

The repayment dataset contains 1,213,446 scheduled instalments.

### Instalment Outcomes

| Payment Status | Share |
|---|---:|
| On time | 85.6% |
| Late (1–30 days) | 5.4% |
| Missed | 9.0% |

The mean delay among late payments is 15.5 days.

### Financial Collection

**10.7% of scheduled money was never received.**

This highlights the difference between counting missed instalments and measuring their financial value.

### Default Timing

| Metric | Result |
|---|---:|
| Median first missed instalment | Instalment 10 |
| Defaults occurring within the first year | 61% |
| Defaulted loans that resume paying | 0% |

In this dataset, default is an absorbing state: once a loan becomes defaulted, it never resumes paying.

This is a property of the synthetic repayment data, not a general assumption about real-world lending.

### Analytical Implications

The timing of missed payments creates opportunities for:

- Time-to-default analysis.
- Survival-style hazard analysis.
- Borrower behaviour segmentation.
- Early-warning feature engineering.
- Instalment-level collection analysis.

---

## 6. Early Repayment Behaviour Provides Actionable Early-Warning Signals

One of the most important discoveries comes from analysing late payments before the first missed instalment.

### Late Payments Before First Miss

| Borrower Group | Late-Payment Frequency |
|---|---:|
| Future defaulters | 20.4% |
| Never-defaulters | 5.3% |

The difference is already visible during the first three instalments:

| Borrower Group | Late-Payment Frequency in Instalments 1–3 |
|---|---:|
| Future defaulters | 18.8% |
| Never-defaulters | 4.5% |

### Six-Instalment Early-Warning Analysis

This analysis examines loans with no missed instalments during their first six instalments.

**Eligible loans: 38,624**

| Late Payments in First 6 Instalments | Later Default Rate |
|---|---:|
| 0 | 3.1% |
| 1 | 11.6% |
| 2 | 35.6% |
| 3+ | 74.8% |

**Visual Comparison**

```text
Later Default Rate by Early Late Payments

0 late  | ███                         3.1%
1 late  | ████████████               11.6%
2 late  | ████████████████████████████████████ 35.6%
3+ late | █████████████████████████████████████████████████████████████████████ 74.8%
```

The pattern holds within each loan duration.

### Early-Warning Rule

An exploratory rule was evaluated:

**Flag borrowers with 2 or more late payments during their first six instalments.**

| Metric | Result |
|---|---:|
| Share of loans flagged | 5.4% |
| Flagged loans that later default | 43.4% |
| Share of all later defaults captured | 32.6% |

This identifies a relatively small group of borrowers with a substantially elevated subsequent default rate.

It provides a starting point for an early-warning model, not a production-ready decision rule.

---

# Implications for Modelling

The exploratory analysis directly informs subsequent machine-learning tasks.

| Finding | Modelling Implication |
|---|---|
| No rejected applications | Models describe approved borrowers only; selection bias must be acknowledged. |
| Default is defined by missed instalments | The target must be constructed consistently from repayment outcomes. |
| Savings-to-loan outperforms monthly income | Prioritise meaningful financial ratios during feature engineering. |
| Duration is associated with default | Include duration in appropriate application-time models. |
| Multiple risk flags show increasing default rates | Evaluate interpretable risk-stratification baselines. |
| Default differs by principal exposure | Evaluate count-based and amount-weighted performance. |
| Target is imbalanced | Consider ROC-AUC, PR-AUC, stratified splits and class weights. |
| Repayment features are observed after approval | Use them for monitoring and early-warning models, not application-time prediction. |
| Early late payments are informative | Develop a separate model using information available after a specified number of instalments. |
| Single vintage | Loan age and calendar time are confounded. |
| Four banks have non-IID populations | Repeat analysis across banks before evaluating federated learning. |

## Two Distinct Modelling Problems

### 1. Application-Time Default Prediction

**Question:** Can default risk be estimated when a customer applies for a loan?

Eligible features must be available at application time.

Potential feature groups:

- Income and savings.
- Existing debt.
- Employment characteristics.
- Requested loan amount.
- Loan duration.
- Engineered financial ratios.

Repayment-derived features must not be included.

### 2. Repayment-Based Early-Warning Prediction

**Question:** Given the first `k` instalments, can subsequent default risk be estimated?

Potential features:

- Number of late instalments.
- Payment delay patterns.
- Instalment-level repayment behaviour.
- Repayment consistency.
- Time-dependent behavioural indicators.

Only information available up to the prediction point should be used.

> [!IMPORTANT]
> **Target Leakage Warning**
>
> Default is defined as having at least one missed instalment.
>
> Repayment-derived features can directly reveal the target.
>
> `interest_rate_pct`, `monthly_installment`, and `late_payments` are decided or observed after approval. They must be excluded from application-time models.
>
> They can be considered for appropriate post-approval monitoring or early-warning tasks, provided the prediction timestamp and target horizon are correctly defined.

---

# Repository Structure

```text
synera-loan-portfolio-eda/
│
├── notebooks/
│   ├── 01_EDA_loan_applications.ipynb
│   ├── 02_EDA_loan_history.ipynb
│   └── 03_EDA_repayments.ipynb
│
├── README.md
│
├── requirements.txt
│
└── banking_federated_data/
    └── banks/
        └── bank_1/
            └── train/
                ├── loan_applications.csv
                ├── loan_history.csv
                └── repayments.csv
```

The structure illustrates the expected data location. The actual dataset is external to this repository.

Additional shared directories:

```text
banking_federated_data/
│
├── banks/
│   ├── bank_1/
│   ├── bank_2/
│   ├── bank_3/
│   └── bank_4/
│
├── global_test/
│
└── reference/
    └── loan_products.csv
```

The notebook data-loading logic searches for the dataset folder in:

1. The current working directory.
2. One directory level above the current working directory.

`BANK_ID` is configurable in the first code cell.

---

# Notebooks

The repository contains three notebooks, each focused on a different stage of the loan lifecycle.

| Notebook | Scope | Main Analytical Work |
|---|---|---|
| [01_EDA_loan_applications.ipynb](notebooks/01_EDA_loan_applications.ipynb) | Application analysis | Data quality, target imbalance, distributions, ratios, group default rates, statistical association, risk heatmaps and risk flags |
| [02_EDA_loan_history.ipynb](notebooks/02_EDA_loan_history.ipynb) | Approved loan analysis | Application consistency, annuity verification, pricing, OLS, instalment burden and portfolio exposure |
| [03_EDA_repayments.ipynb](notebooks/03_EDA_repayments.ipynb) | Repayment analysis | Schedule integrity, payment timing, loan age, hazard, time-to-default and early-warning signals |

All notebooks contain saved outputs so their analyses and visualisations render directly on GitHub.

Every chart is followed by an automatically generated **Insights** box. Numerical insights are computed from the underlying data.

<details>
<summary><strong>Notebook 01 — Loan Applications EDA</strong></summary>

File: `01_EDA_loan_applications.ipynb`

Focus: Understanding borrower characteristics and application-time risk.

Analysis includes:

- Data quality.
- Target distribution and class imbalance.
- Numerical distributions and skewness.
- Engineered financial ratios.
- Loan-to-income ratio.
- Expense ratio.
- Savings-to-loan ratio.
- Default rates across borrower groups.
- Univariate ROC-AUC.
- Chi-square tests.
- Cramer's V.
- Risk heatmaps with small-sample cells hidden.
- Five-flag risk ladder.
- Cohen's d.
- Edge-case investigation.

**Main objective:** Identify applicant characteristics and engineered features with the strongest descriptive relationship to default.

</details>

<details>
<summary><strong>Notebook 02 — Loan History EDA</strong></summary>

File: `02_EDA_loan_history.ipynb`

Focus: Understanding approved loan terms, pricing and financial exposure.

Analysis includes:

- Consistency between applications and approved loans.
- Monthly instalment verification using the standard annuity formula.
- Loan pricing compared with the product catalogue.
- OLS analysis of interest-rate drivers.
- Instalment burden.
- Late-payment characteristics.
- Portfolio exposure.
- Principal concentration curves.
- Count-weighted versus amount-weighted analysis.

**Main objective:** Understand how loan structure, pricing and repayment obligations shape portfolio-level exposure.

</details>

<details>
<summary><strong>Notebook 03 — Repayments EDA</strong></summary>

File: `03_EDA_repayments.ipynb`

Focus: Understanding repayment behaviour and the timing of default.

Analysis includes:

- Repayment schedule integrity.
- Payment timing and status.
- Behaviour by loan age.
- Hazard-style analysis.
- Time-to-default.
- Post-default behaviour.
- Money collected versus missed.
- Early-warning indicators.
- Borrower behaviour types.

**Main objective:** Identify behavioural signals during repayment and establish a foundation for time-dependent default prediction.

</details>

---

# Methods

The project combines statistical analysis, financial feature engineering, exposure analysis and time-dependent repayment analysis.

### 1. Exploratory Data Analysis

- Numerical and categorical distributions.
- Missingness and data-quality checks.
- Skewness analysis.
- Target imbalance.
- Cross-dataset consistency.
- Edge-case investigation.

### 2. Feature Engineering

Financial ratios were constructed to represent borrowers' financial positions more meaningfully.

Examples include:

- Loan-to-income ratio.
- Expense ratio.
- Savings-to-loan ratio.
- Instalment burden.
- Risk-flag indicators.

### 3. Statistical Analysis

| Method | Purpose |
|---|---|
| Univariate ROC-AUC | Evaluate individual feature discrimination |
| Chi-square test | Assess categorical association |
| Cramer's V | Measure categorical association strength |
| Cohen's d | Measure standardised group differences |
| OLS regression | Examine observable interest-rate drivers |
| Group-level default rates | Compare risk across borrower segments |

Sample sizes are displayed on group-analysis bars, and small-sample cells are hidden in risk heatmaps.

### 4. Portfolio Exposure Analysis

- Default by loan count.
- Default by principal.
- Scheduled interest exposure.
- Largest-loan concentration.
- Defaulted-principal concentration.
- Loan-duration exposure.
- Instalment-burden analysis.

### 5. Repayment and Time-to-Default Analysis

- Payment status classification.
- Payment timing analysis.
- Loan-age segmentation.
- Survival-style hazard analysis.
- Time-to-first-missed-instalment.
- Post-default behaviour.
- Early-warning thresholds.
- Borrower behaviour segmentation.

### 6. Memory-Safe Processing

The repayment dataset contains more than 1.2 million records.

Processing uses:

- Typed columns.
- Vectorised flags.
- Efficient transformations.
- Focused aggregation.
- Avoidance of unnecessary row-wise processing.

### 7. Data-Driven Reporting

Each notebook combines visual analysis with automatically generated insight summaries.

The objective is to make every chart answer a specific analytical question.

---

# Getting Started

## Prerequisites

- Python.
- JupyterLab.
- Git.
- Access to the external synthetic banking dataset.

### 1. Clone the Repository

```bash
git clone https://github.com/RahmaAshrafAli-Engineer/synera-loan-portfolio-eda.git

cd synera-loan-portfolio-eda
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Obtain the Dataset

The approximately 1.6 GB dataset is not included in this repository.

Place the externally provided dataset in the expected structure:

```text
banking_federated_data/
└── banks/
    └── bank_1/
        └── train/
            ├── loan_applications.csv
            ├── loan_history.csv
            └── repayments.csv
```

The shared reference file is expected at:

```text
banking_federated_data/reference/loan_products.csv
```

### 5. Launch JupyterLab

```bash
jupyter lab
```

### 6. Run the Notebooks

Execute notebooks in the following order:

1. `01_EDA_loan_applications.ipynb`
2. `02_EDA_loan_history.ipynb`
3. `03_EDA_repayments.ipynb`

### 7. Configure the Bank

The `BANK_ID` variable can be modified in the first code cell of each notebook.

This allows the analysis to be adapted to another simulated bank when its corresponding dataset is available.

---

# Data Definitions

### Core Datasets

| Dataset | Grain | Records |
|---|---|---:|
| loan_applications | One application per loan | 40,000 |
| loan_history | One approved loan per loan | 40,000 |
| repayments | One scheduled instalment per record | 1,213,446 |

### Default Definition

A loan is classified as defaulted if it has at least one missed instalment.

No other condition is used to define the default label.

### Debt-to-Income Ratio

The dataset defines:

```text
debt_to_income_ratio =
existing_debt / (36 × monthly_income)
```

This measures existing debt relative to three years of income.

It is not the conventional monthly-payment DTI definition commonly used in lending.

### Monthly Instalment

The monthly instalment matches the standard annuity formula in 100% of loans.

### Late Payments

The `late_payments` field equals the number of instalments classified as Paid Late.

It is an observed repayment characteristic rather than an original application attribute.

### Repayment Outcomes

| Status | Meaning |
|---|---|
| On time | Payment received on time |
| Late | Payment received 1–30 days late |
| Missed | Scheduled instalment not paid |

---

# Data Quality and Modelling Considerations

<details>
<summary><strong>1. Approved-Borrower Selection Bias</strong></summary>

Every application became a loan.

There are no rejected applications.

Therefore, the dataset cannot establish how rejected applicants would have behaved if they had received a loan.

Models describe approved borrowers only.

</details>

<details>
<summary><strong>2. Target Definition and Leakage</strong></summary>

Default is defined by repayment outcomes:

```text
default = at least one Missed instalment
```

Any feature derived from the same repayment schedule must be assessed carefully.

Using information that occurs after the prediction point can reveal the target and create leakage.

</details>

<details>
<summary><strong>3. Post-Approval Features</strong></summary>

The following fields are decided or observed after approval:

- `interest_rate_pct`
- `monthly_installment`
- `late_payments`

They are inappropriate for an application-time prediction model.

They may be useful for monitoring or early-warning models, depending on the prediction timestamp.

</details>

<details>
<summary><strong>4. Non-Standard DTI Definition</strong></summary>

The supplied DTI definition uses existing debt divided by 36 times monthly income.

This differs from the conventional monthly debt-payment-to-monthly-income interpretation.

The distinction must be preserved when interpreting results or comparing the feature with external studies.

</details>

<details>
<summary><strong>5. Single-Vintage Data</strong></summary>

All loans start in July 2021.

Loan age and calendar time are therefore confounded.

The data does not provide multiple origination vintages for evaluating changes across different origination periods.

</details>

<details>
<summary><strong>6. Imbalanced Target</strong></summary>

The default rate is 10.4%.

Future classification models should consider:

- ROC-AUC.
- PR-AUC.
- Stratified train/test splits.
- Class weights.
- Evaluation by loan count.
- Evaluation weighted by loan amount.

Accuracy alone would not adequately describe performance on this imbalanced target.

</details>

---

# Limitations

The findings must be interpreted within the boundaries of the dataset.

| Limitation | Consequence |
|---|---|
| Synthetic data | Relationships reflect generator assumptions. |
| One bank profile | Findings describe Bank 1 only. |
| Training split only | Results are not independent test-set performance. |
| No rejected applications | Applicant selection bias cannot be evaluated. |
| Single vintage | Loan age and calendar time are confounded. |
| No cures | Defaulted loans never resume paying in this dataset. |
| Descriptive analysis | Associations do not establish causation. |
| Imbalanced target | Evaluation requires metrics beyond accuracy. |

This repository is an exploratory analytical foundation.

It does not claim to deliver a production-ready credit-risk model, validated lending policy or causal explanation for default.

---

# Roadmap

The next steps build on the findings and modelling considerations established by the EDA.

- [ ] Develop an application-time default prediction model using leakage-safe features.
- [ ] Develop an early-warning model using repayment information available after the first `k` instalments.
- [ ] Develop a survival model for time-to-default.
- [ ] Repeat the exploratory analysis on Banks 2, 3 and 4.
- [ ] Compare distributions and risk patterns across all four simulated banks.
- [ ] Investigate the implications of non-IID customer populations for Federated Learning.

### Connection to Federated Learning

The four-bank synthetic dataset was designed with deliberately different customer populations.

This creates a non-IID learning environment.

Repeating the same analytical workflow across the four bank profiles provides a foundation for understanding:

- Differences in customer distributions.
- Differences in loan characteristics.
- Differences in default patterns.
- Differences in repayment behaviour.
- Challenges associated with distributed model training.

The broader SYNERA project investigates how banks can learn from shared patterns without exchanging raw customer data.

This repository contributes the exploratory evidence needed to understand individual bank profiles before evaluating federated approaches.

---

# About

## Project

**SYNERA – Federated Banking Intelligence System**

A team project at the intersection of Artificial Intelligence and FinTech.

The broader system combines customer segmentation, personalised loan recommendations and Federated Learning across four simulated banks.

This repository focuses on the loan-portfolio analysis of **Bank 1 (CIB simulated profile)**.

## My Role

**Rahma Ashraf Ali Faragallah**

AI Lead & AI Developer | Team Leader

My contributions include:

- Developing the customer segmentation model using K-Means for Bank 1.
- Conducting end-to-end exploratory analysis of the Bank 1 loan portfolio.
- Investigating application-level default patterns.
- Engineering financial ratios and risk indicators.
- Analysing approved loan terms and portfolio exposure.
- Investigating repayment behaviour across more than 1.2 million scheduled instalments.
- Identifying early-warning indicators from repayment histories.
- Translating statistical findings into modelling considerations.

## Skills Demonstrated

| Area | Skills |
|---|---|
| Data Analysis | EDA, data quality assessment, distribution analysis |
| Python | Data manipulation, vectorised processing, notebook analysis |
| Feature Engineering | Financial ratios, risk flags, behavioural features |
| Statistics | ROC-AUC, Chi-square, Cramer's V, Cohen's d, OLS |
| Financial Analytics | Credit risk, default analysis, portfolio exposure |
| Time-Dependent Analysis | Hazard analysis, time-to-default, repayment behaviour |
| Machine Learning | K-Means, feature evaluation, modelling preparation |
| Data Storytelling | Analytical visualisations, automated insights |
| AI & FinTech | Federated Learning concepts, non-IID data, banking intelligence |

## Related Work

This repository is part of the broader SYNERA project.

**Other related work:**

- Customer Segmentation — K-Means clustering on Bank 1.
- SYNERA Federated Banking Intelligence System — [Project Repository / Link Placeholder](YOUR-RELATED-PROJECT-LINK).

---

# Contact

**Rahma Ashraf Ali Faragallah**

- GitHub: [RahmaAshrafAli-Engineer](https://github.com/RahmaAshrafAli-Engineer)
- LinkedIn: [Rahma Ashraf Ali Faragallah](https://www.linkedin.com/in/rahma-faragallah-22b132321/)

---

<div align="center">

**SYNERA | Loan Portfolio EDA**

*Understanding borrower risk, financial exposure and repayment behaviour through data.*

Part of **SYNERA – Federated Banking Intelligence System**

</div>
