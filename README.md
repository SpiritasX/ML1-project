# Hybrid System For Predicting Heart Attack Survival Rate

A machine learning project that builds a hybrid ensemble system for predicting patient survival (binary outcome) after heart failure using the UCI Heart Failure Clinical Records dataset.

The system combines multiple models (SVM, Gradient Boosting, Logistic Regression, etc.) using a manually designed decision logic to improve prediction reliability, considering the small size of the training data.

## Motivation

Predicting survival after heart failure is a critical clinical task. This project explores whether combining specialized models can outperform single-model approaches, as well as using different approaches like Leave-One-Out cross-validation (LOOCV) to combat the small amount of data.

## Hybrid System Design

The final prediction is obtained by combining models with different strengths observed during evaluation.

### Model performance (before including time)

- **Support Vector Machine (SVM)**
  - Trained on all features
  - Strong performance in identifying **true negatives**
  - Used as a high-confidence filter

- **Gradient Boosting**
  - Trained on selected important features (found with feature analysis)
  - Trained using Leave-One-Out Cross-Validation (LOOCV)
  - Best accuracy score

- **Random Forest**
  - Trained on selected important features (found with feature analysis)
  - Trained using Monte-Carlo (MC)
  - Overall best model

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>MCC</th>
      <th>F1 Score</th>
      <th>Accuracy</th>
      <th>TP Rate</th>
      <th>TN Rate</th>
      <th>PR AUC</th>
      <th>ROC AUC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class='model-name'>Random Forest (MC All Features (except time))</td>
      <td class=''>0.353</td>
      <td class=''>0.520</td>
      <td class=''>0.733</td>
      <td class=''>0.464</td>
      <td class=''>0.858</td>
      <td class=''>0.630</td>
      <td class=''>0.779</td>
    </tr>
    <tr>
      <td class='model-name'>Gradient Boosting (MC All Features (except time))</td>
      <td class=''>0.345</td>
      <td class=''>0.528</td>
      <td class=''>0.726</td>
      <td class=''>0.495</td>
      <td class=''>0.833</td>
      <td class=''>0.597</td>
      <td class=''>0.743</td>
    </tr>
    <tr>
      <td class='model-name'>SVM (Radial) (MC All Features (except time))</td>
      <td class=''>0.000</td>
      <td class=''>0.000</td>
      <td class=''>0.683</td>
      <td class=''>0.000</td>
      <td class='best-value'><strong>1.000</strong></td>
      <td class=''>0.378</td>
      <td class=''>0.508</td>
    </tr>
    <tr>
      <td class='model-name'>Logistic Regression (MC All Features (except time))</td>
      <td class=''>0.363</td>
      <td class=''>0.518</td>
      <td class=''>0.740</td>
      <td class=''>0.447</td>
      <td class=''>0.876</td>
      <td class=''>0.641</td>
      <td class=''>0.774</td>
    </tr>
    <tr>
      <td class='model-name'>Random Forest (LOOCV All Features (except time))</td>
      <td class=''>0.000</td>
      <td class=''>0.137</td>
      <td class=''>0.729</td>
      <td class=''>0.137</td>
      <td class=''>0.592</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>Gradient Boosting (LOOCV All Features (except time))</td>
      <td class=''>0.000</td>
      <td class=''>0.151</td>
      <td class=''>0.726</td>
      <td class=''>0.151</td>
      <td class=''>0.575</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>SVM (Radial) (LOOCV All Features (except time))</td>
      <td class=''>0.000</td>
      <td class=''>0.000</td>
      <td class=''>0.679</td>
      <td class=''>0.000</td>
      <td class=''>0.679</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>Logistic Regression (LOOCV All Features (except time))</td>
      <td class=''>0.000</td>
      <td class=''>0.137</td>
      <td class=''>0.739</td>
      <td class=''>0.137</td>
      <td class=''>0.602</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>Random Forest (MC Most Important Features)</td>
      <td class='best-value'><strong>0.395</strong></td>
      <td class='best-value'><strong>0.579</strong></td>
      <td class=''>0.739</td>
      <td class='best-value'><strong>0.571</strong></td>
      <td class=''>0.817</td>
      <td class='best-value'><strong>0.658</strong></td>
      <td class='best-value'><strong>0.790</strong></td>
    </tr>
    <tr>
      <td class='model-name'>Gradient Boosting (MC Most Important Features)</td>
      <td class=''>0.365</td>
      <td class=''>0.521</td>
      <td class=''>0.740</td>
      <td class=''>0.454</td>
      <td class=''>0.872</td>
      <td class=''>0.636</td>
      <td class=''>0.745</td>
    </tr>
    <tr>
      <td class='model-name'>SVM (Radial) (MC Most Important Features)</td>
      <td class=''>0.311</td>
      <td class=''>0.436</td>
      <td class=''>0.726</td>
      <td class=''>0.340</td>
      <td class=''>0.904</td>
      <td class=''>0.592</td>
      <td class=''>0.695</td>
    </tr>
    <tr>
      <td class='model-name'>Logistic Regression (MC Most Important Features)</td>
      <td class=''>0.348</td>
      <td class=''>0.440</td>
      <td class=''>0.744</td>
      <td class=''>0.329</td>
      <td class=''>0.936</td>
      <td class=''>0.637</td>
      <td class=''>0.756</td>
    </tr>
    <tr>
      <td class='model-name'>Random Forest (LOOCV Most Important Features)</td>
      <td class=''>0.000</td>
      <td class=''>0.201</td>
      <td class=''>0.756</td>
      <td class=''>0.201</td>
      <td class=''>0.555</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>Gradient Boosting (LOOCV Most Important Features)</td>
      <td class=''>0.000</td>
      <td class=''>0.161</td>
      <td class='best-value'><strong>0.766</strong></td>
      <td class=''>0.161</td>
      <td class=''>0.605</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>SVM (Radial) (LOOCV Most Important Features)</td>
      <td class=''>0.000</td>
      <td class=''>0.127</td>
      <td class=''>0.736</td>
      <td class=''>0.127</td>
      <td class=''>0.609</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
    <tr>
      <td class='model-name'>Logistic Regression (LOOCV Most Important Features)</td>
      <td class=''>0.000</td>
      <td class=''>0.107</td>
      <td class=''>0.742</td>
      <td class=''>0.107</td>
      <td class=''>0.635</td>
      <td class=''>0.321</td>
      <td class=''>nan</td>
    </tr>
  </tbody>
</table>

### Decision Logic (after including time)

The final prediction is determined using a weighted voting mechanism based on model confidence scores.

Models used in final decision
- SVM (TN Specialist)
  - Specialized in identifying survival cases (true negatives)
  - Given higher influence when predicting survival
- Logistic Regression
  - Best-performing general model
  - Given the highest overall weight in decision making

> Note: The hybrid strategy is manually designed based on evaluation results rather than automated ensemble learning.

### Weighted Voting Mechanism

Each model contributes to either a death vote or a survival vote, weighted by its confidence:
- SVM contribution
  - If predicting survival (0):
    - Adds: confidence * 1.5 to survival vote (extra weight due to TN specialization)
  - If predicting death (1):
    - Adds: confidence to death vote
- Logistic Regression contribution
  - If predicting death (1):
    - Adds: confidence * 2.0 to death vote (highest weight as the best overall model)
  - If predicting survival (0):
    - Adds: confidence * 2.0 to survival vote

## Why this matters

Given the size of the data set, it is incredibly difficult to make any confident decisions from simply feeding a model with data. Most models don't work well by themselves on little amounts of data so we use different techniques to go around such obstacles.

## Dataset

- Source: UCI Heart Failure Clinical Records Dataset
- Samples: 299 patients
- Target: Survival (DEATH_EVENT: 0 = survived, 1 = died)
- Features include:
  - Age
  - Serum creatinine
  - Ejection fraction
  - Blood pressure
  - etc.

## Quick Start

Setup can be done with the prepared installation script for both Windows and Linux which:
- Creates and activates a virtual environment
- Updates pip and installs requirements

### Requirements:
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- ucimlrepo (used for downloading the dataset)

### Windows

```cmd
install.cmd
```

### Linux

```bash
./install.sh
```

## Usage

The main script fetches data automatically from UCI repository and runs a demo and an evaluation of the hybrid system.

Feature analysis and feature importance scripts can be run directly, in which case they will produce different data diagrams presenting the analysis results.
