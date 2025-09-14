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
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, matthews_corrcoef, roc_auc_score, 
                           average_precision_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate a model and return comprehensive metrics"""
    
    # Train and predict
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    tp_rate = tp / (tp + fn)  # Sensitivity/Recall
    tn_rate = tn / (tn + fp)  # Specificity
    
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

def run_prediction_analysis():
    """Run comprehensive prediction analysis"""
    
    print("=== HEART FAILURE DEATH PREDICTION ANALYSIS ===")
    print("Based on research paper methodology\n")
    
    # Load data
    X, y = load_data()
    
    # Remove time feature as specified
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
    
    # Run analysis for both feature sets
    results = []
    
    for feature_set_name, X_data in [("All Features (except time)", X_no_time), 
                                   ("Most Important Features", X_important)]:
        
        print(f"=== ANALYSIS WITH {feature_set_name.upper()} ===")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_data, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        print()
        
        # Evaluate each model
        for model_name, model in models.items():
            print(f"Evaluating {model_name}...")
            
            # Run multiple iterations (like research paper - 100 executions)
            iterations = 50  # Reduced for faster execution
            metrics_list = []
            
            for i in range(iterations):
                # Re-split data for each iteration
                X_train_iter, X_test_iter, y_train_iter, y_test_iter = train_test_split(
                    X_data, y, test_size=0.2, random_state=i, stratify=y
                )
                
                metrics = evaluate_model(model, X_train_iter, X_test_iter, 
                                       y_train_iter, y_test_iter, model_name)
                metrics_list.append(metrics)
            
            # Calculate mean metrics
            mean_metrics = {
                'Model': f"{model_name} ({feature_set_name})",
                'MCC': np.mean([m['MCC'] for m in metrics_list]),
                'F1_score': np.mean([m['F1_score'] for m in metrics_list]),
                'Accuracy': np.mean([m['Accuracy'] for m in metrics_list]),
                'TP_rate': np.mean([m['TP_rate'] for m in metrics_list]),
                'TN_rate': np.mean([m['TN_rate'] for m in metrics_list]),
                'PR_AUC': np.mean([m['PR_AUC'] for m in metrics_list]),
                'ROC_AUC': np.mean([m['ROC_AUC'] for m in metrics_list])
            }
            
            results.append(mean_metrics)
            
            # Print results for this model
            print(f"Results (mean of {iterations} executions):")
            for metric, value in mean_metrics.items():
                if metric != 'Model':
                    print(f"  {metric}: {value:.3f}")
            print()
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Create and save HTML table
    create_html_results_table(results_df)
    
    print("=== RESULTS SUMMARY ===")
    print("Results saved as HTML table: 'results_table.html'")
    print("\nOur Results:")
    print(results_df.to_string(index=False, float_format='%.3f'))
    
    return results_df

def create_html_results_table(results_df):
    """Create a nicely formatted HTML table of results"""
    
    # Format the DataFrame for better display
    display_df = results_df.copy()
    
    # Rename columns for better display
    display_df.columns = ['Model', 'MCC', 'F1 Score', 'Accuracy', 'TP Rate', 'TN Rate', 'PR AUC', 'ROC AUC']
    
    # Round all numeric columns to 3 decimal places
    numeric_cols = ['MCC', 'F1 Score', 'Accuracy', 'TP Rate', 'TN Rate', 'PR AUC', 'ROC AUC']
    for col in numeric_cols:
        display_df[col] = display_df[col].round(3)
    
    # Create HTML table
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
            <p><strong>Methodology:</strong> Mean of 50 executions with 80/20 train-test split, stratified sampling.</p>
            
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
    
    # Find best values for each metric to highlight
    best_values = {}
    for col in numeric_cols:
        best_values[col] = display_df[col].max()
    
    # Add table rows
    for _, row in display_df.iterrows():
        html_content += "                    <tr>\n"
        html_content += f"                        <td class='model-name'>{row['Model']}</td>\n"
        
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
    
    # Save HTML file
    with open('results_table.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("HTML results table created: 'results_table.html'")

if __name__ == "__main__":
    results = run_prediction_analysis()
