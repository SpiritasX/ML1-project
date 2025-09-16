from utils import load_data
from feature_importance import analyze_feature_importance, k_important_features
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, LeaveOneOut
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, matthews_corrcoef, roc_auc_score, 
                           average_precision_score, confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate a model and return comprehensive metrics"""
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    # Confusion matrix - handle single sample case (LOOCV)
    cm = confusion_matrix(y_test, y_pred)
    if cm.size == 1:
        actual_class = y_test.iloc[0] if hasattr(y_test, 'iloc') else y_test[0]
        predicted_class = y_pred[0]
        
        if actual_class == 0 and predicted_class == 0:  # True negative
            tn, fp, fn, tp = 1, 0, 0, 0
        elif actual_class == 1 and predicted_class == 1:  # True positive
            tn, fp, fn, tp = 0, 0, 0, 1
        elif actual_class == 0 and predicted_class == 1:  # False positive
            tn, fp, fn, tp = 0, 1, 0, 0
        else:  # actual_class == 1 and predicted_class == 0: False negative
            tn, fp, fn, tp = 0, 0, 1, 0
    else:
        tn, fp, fn, tp = cm.ravel()
    
    tp_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity/Recall
    tn_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    
    return {
        'Model': model_name,
        'MCC': mcc,
        'F1_score': f1,
        'Accuracy': accuracy,
        'TP_rate': tp_rate,
        'TN_rate': tn_rate,
        'PR_AUC': pr_auc,
        'ROC_AUC': roc_auc
    }

def monte_carlo_cv_evaluation(models, X_data, y, iterations=50):
    """Monte Carlo CV (random splits repeated)"""
    results = []
    for model_name, model in models.items():
        metrics_list = []
        for i in range(iterations):
            X_train, X_test, y_train, y_test = train_test_split(
                X_data, y, test_size=0.2, random_state=i, stratify=y
            )
            metrics = evaluate_model(model, X_train, X_test, y_train, y_test, model_name)
            metrics_list.append(metrics)
        
        mean_metrics = {k: np.mean([m[k] for m in metrics_list]) if k != 'Model' else f"{model_name}" 
                        for k in metrics_list[0]}
        results.append(mean_metrics)
    return pd.DataFrame(results)

def loocv_evaluation(models, X_data, y):
    """Leave-One-Out Cross-Validation"""
    loo = LeaveOneOut()
    results = []
    for model_name, model in models.items():
        metrics_list = []
        for train_idx, test_idx in loo.split(X_data):
            X_train, X_test = X_data.iloc[train_idx], X_data.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            metrics = evaluate_model(model, X_train, X_test, y_train, y_test, model_name)
            metrics_list.append(metrics)
        mean_metrics = {k: np.mean([m[k] for m in metrics_list]) if k != 'Model' else f"{model_name}" 
                        for k in metrics_list[0]}
        results.append(mean_metrics)
    return pd.DataFrame(results)

def run_prediction_analysis():
    """Run comprehensive prediction analysis"""
    
    print("=== HEART FAILURE DEATH PREDICTION ANALYSIS ===")
    print("Based on research paper methodology\n")
    
    X, y = load_data()

    X_no_time = X.drop(columns=["time"])
    
    print(f"Dataset shape: {X_no_time.shape}")
    print(f"Features: {list(X_no_time.columns)}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    print()
    
    # Get most important features
    print("=== IDENTIFYING MOST IMPORTANT FEATURES ===")
    important_features = k_important_features(*analyze_feature_importance(X_no_time, y), top_k=2)['feature'].to_list()
    print(f"Top 2 most important features: {important_features}")
    X_important = X_no_time[important_features]
    print(f"Shape with important features: {X_important.shape}")
    print()
    
    # Define models (matching research paper)
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM (Radial)': SVC(kernel='rbf', probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    all_results = []
    
    for feature_set_name, X_data in [("All Features (except time)", X_no_time), 
                                   ("Most Important Features", X_important)]:
        
        print(f"=== ANALYSIS WITH {feature_set_name.upper()} ===")
        
        # Run Monte Carlo
        print("Running Monte Carlo Cross-Validation...")
        mc_results = monte_carlo_cv_evaluation(models, X_data, y, iterations=50)
        mc_results['Model'] = mc_results['Model'] + f" (MC - {feature_set_name})"
        create_html_results_table(mc_results, filename=f"html/results_table_mc_{feature_set_name.replace(' ', '_').lower()}.html")
        
        # Run LOOCV
        print("Running Leave-One-Out Cross-Validation...")
        loocv_results = loocv_evaluation(models, X_data, y)
        loocv_results['Model'] = loocv_results['Model'] + f" (LOOCV - {feature_set_name})"
        create_html_results_table(loocv_results, filename=f"html/results_table_loocv_{feature_set_name.replace(' ', '_').lower()}.html")
        
        # Store results for summary
        all_results.extend(mc_results.to_dict('records'))
        all_results.extend(loocv_results.to_dict('records'))
        
        print(f"Completed analysis for {feature_set_name}\n")
    
    results_df = pd.DataFrame(all_results)
    
    create_html_results_table(results_df, filename="html/results_table_combined.html")
    
    print("=== RESULTS SUMMARY ===")
    print("Results saved as HTML tables in html/ folder:")
    print("- html/results_table_mc_all_features_(except_time).html")
    print("- html/results_table_loocv_all_features_(except_time).html") 
    print("- html/results_table_mc_most_important_features.html")
    print("- html/results_table_loocv_most_important_features.html")
    print("- html/results_table_combined.html")
    print("\nCombined Results:")
    print(results_df.to_string(index=False, float_format='%.3f'))
    
    return results_df

def run_final_model(X, y):
    """Run logistic regression with EF + SC + time (final model)"""
    
    print("=== FINAL MODEL (Logistic Regression: EF + SC + Time) ===")
    
    features = ["ejection_fraction", "serum_creatinine", "time"]
    X_final = X[features]
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    
    # Monte Carlo CV
    mc_results = monte_carlo_cv_evaluation({"Logistic Regression": model}, X_final, y, iterations=50)
    mc_results['Model'] = mc_results['Model'] + " (MC - Final)"
    create_html_results_table(mc_results, filename="html/results_table_mc_final.html")
    
    # LOOCV
    loocv_results = loocv_evaluation({"Logistic Regression": model}, X_final, y)
    loocv_results['Model'] = loocv_results['Model'] + " (LOOCV - Final)"
    create_html_results_table(loocv_results, filename="html/results_table_loocv_final.html")
    
    # Combine
    combined = pd.concat([mc_results, loocv_results], ignore_index=True)
    create_html_results_table(combined, filename="html/results_table_final_combined.html")
    
    print("Final results saved in html/:")
    print("- html/results_table_mc_final.html")
    print("- html/results_table_loocv_final.html")
    print("- html/results_table_final_combined.html")
    print()
    
    return combined

def create_html_results_table(results_df, filename="results_table.html"):
    """Create a nicely formatted HTML table of results"""
    
    display_df = results_df.copy()
    
    display_df.columns = ['Model', 'MCC', 'F1 Score', 'Accuracy', 'TP Rate', 'TN Rate', 'PR AUC', 'ROC AUC']
    
    numeric_cols = ['MCC', 'F1 Score', 'Accuracy', 'TP Rate', 'TN Rate', 'PR AUC', 'ROC AUC']
    for col in numeric_cols:
        display_df[col] = display_df[col].round(3)
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Heart Failure Prediction Results</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 40px;
                background-color: #f5f5f5;
            }
            .container {
                background-color: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                max-width: 1200px;
                margin: 0 auto;
            }
            h1 {
                color: #2c3e50;
                text-align: center;
                margin-bottom: 30px;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }
            th, td {
                padding: 12px;
                text-align: center;
                border: 1px solid #ddd;
            }
            th {
                background-color: #3498db;
                color: white;
                font-weight: bold;
            }
            tr:nth-child(even) {
                background-color: #f2f2f2;
            }
            tr:hover {
                background-color: #e8f4fd;
            }
            .model-name {
                text-align: left;
                font-weight: bold;
                color: #2c3e50;
            }
            .best-value {
                background-color: #2ecc71 !important;
                color: white;
                font-weight: bold;
            }
            .summary {
                margin-top: 30px;
                padding: 20px;
                background-color: #ecf0f1;
                border-radius: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Heart Failure Death Prediction Results</h1>
            <p><strong>Analysis:</strong> Comparison of different machine learning models using all features vs. top 2 most important features.</p>
            <p><strong>Methodology:</strong> Monte Carlo CV (50 iterations) and Leave-One-Out Cross-Validation for comprehensive model evaluation.</p>
            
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
    """
    
    best_values = {}
    for col in numeric_cols:
        best_values[col] = display_df[col].max()
    
    for _, row in display_df.iterrows():
        html_content += "                    <tr>\n"
        model_name = row['Model']
        if 'Monte Carlo' in model_name or 'MC' in model_name:
            model_name = model_name.replace('Monte Carlo Cross-Validation', 'MC').replace('(MC - ', '(MC ')
        if 'Leave-One-Out' in model_name or 'LOOCV' in model_name:
            model_name = model_name.replace('Leave-One-Out Cross-Validation', 'LOOCV').replace('(LOOCV - ', '(LOOCV ')
        html_content += f"                        <td class='model-name'>{model_name}</td>\n"
        
        for col in numeric_cols:
            value = row[col]
            cell_class = "best-value" if value == best_values[col] else ""
            html_content += f"                        <td class='{cell_class}'>{value:.3f}</td>\n"
        
        html_content += "                    </tr>\n"
    
    html_content += """
                </tbody>
            </table>
            
            <div class="summary">
                <h3>Key Findings:</h3>
                <ul>
                    <li><strong>Best Overall Performance:</strong> Models with green highlighting show the best performance for each metric</li>
                    <li><strong>Feature Selection Impact:</strong> Compare performance between "All Features" vs "Most Important Features" variants</li>
                    <li><strong>Model Comparison:</strong> Random Forest, Gradient Boosting, SVM, and Logistic Regression results</li>
                    <li><strong>Metrics:</strong> MCC (Matthews Correlation Coefficient), F1 Score, Accuracy, TP/TN Rates, PR AUC, ROC AUC</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML results table created: '{filename}'")

if __name__ == "__main__":
    results_1 = run_prediction_analysis()

    results_2 = run_final_model(*load_data())

    create_html_results_table(pd.concat([results_1, results_2], ignore_index=True), "html/results_table_final_comparison.html")
