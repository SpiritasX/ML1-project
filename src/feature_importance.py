from utils import load_data
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')  # Use non-interactive backend
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import f_classif

plt.style.use('default')

def analyze_feature_importance(X, y):
    """Analyze feature importance using multiple methods"""
    
    print("\n=== FEATURE IMPORTANCE ANALYSIS ===")
    
    # Split data for training
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Decision Tree Feature Importance
    print("\n1. Decision Tree Feature Importance:")
    dt = DecisionTreeClassifier(random_state=42, max_depth=10)
    dt.fit(X_train, y_train)
    dt_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': dt.feature_importances_
    }).sort_values('importance', ascending=False)
    print(dt_importance)
    
    # 2. Random Forest with Gini Feature Importance
    print("\n2. Random Forest (Gini) Feature Importance:")
    rf_gini = RandomForestClassifier(n_estimators=100, criterion='gini', random_state=42)
    rf_gini.fit(X_train, y_train)
    rf_gini_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_gini.feature_importances_
    }).sort_values('importance', ascending=False)
    print(rf_gini_importance)
    
    # 3. Random Forest with Log Loss Feature Importance
    print("\n3. Random Forest (Log Loss) Feature Importance:")
    rf_logloss = RandomForestClassifier(n_estimators=100, criterion='log_loss', random_state=42)
    rf_logloss.fit(X_train, y_train)
    rf_logloss_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_logloss.feature_importances_
    }).sort_values('importance', ascending=False)
    print(rf_logloss_importance)
    
    # 4. Logistic Regression Coefficients
    print("\n4. Logistic Regression Coefficients:")
    lr = LogisticRegression(random_state=42, max_iter=10000)
    lr.fit(X_train, y_train)
    lr_importance = pd.DataFrame({
        'feature': X.columns,
        'coefficient': lr.coef_[0],
        'abs_coefficient': np.abs(lr.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)
    print(lr_importance[['feature', 'coefficient', 'abs_coefficient']])
    
    # 5. F-score (ANOVA F-test)
    print("\n5. F-score Feature Selection:")
    f_scores, f_pvalues = f_classif(X_train, y_train)
    f_importance = pd.DataFrame({
        'feature': X.columns,
        'f_score': f_scores,
        'p_value': f_pvalues
    }).sort_values('f_score', ascending=False)
    print(f_importance)
    
    return dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance

def create_feature_importance_plots(dt_imp, rf_gini_imp, rf_logloss_imp, lr_imp, f_imp):
    """Create feature importance visualization plots"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Decision Tree Importance
    axes[0, 0].barh(dt_imp['feature'], dt_imp['importance'])
    axes[0, 0].set_title('Decision Tree Feature Importance')
    axes[0, 0].set_xlabel('Importance')
    
    # 2. Random Forest (Gini) Importance
    axes[0, 1].barh(rf_gini_imp['feature'], rf_gini_imp['importance'])
    axes[0, 1].set_title('Random Forest (Gini) Feature Importance')
    axes[0, 1].set_xlabel('Importance')
    
    # 3. Random Forest (Log Loss) Importance
    axes[0, 2].barh(rf_logloss_imp['feature'], rf_logloss_imp['importance'])
    axes[0, 2].set_title('Random Forest (Log Loss) Feature Importance')
    axes[0, 2].set_xlabel('Importance')
    
    # 4. Logistic Regression Coefficients
    axes[1, 0].barh(lr_imp['feature'], lr_imp['abs_coefficient'])
    axes[1, 0].set_title('Logistic Regression |Coefficients|')
    axes[1, 0].set_xlabel('Absolute Coefficient')
    
    # 5. F-scores
    axes[1, 1].barh(f_imp['feature'], f_imp['f_score'])
    axes[1, 1].set_title('F-score Feature Selection')
    axes[1, 1].set_xlabel('F-score')
    
    # 6. Combined ranking
    combined_scores = k_important_features(dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance, top_k=20)
    
    axes[1, 2].barh(combined_scores['feature'], combined_scores['avg_score'])
    axes[1, 2].set_title('Combined Feature Importance (Normalized)')
    axes[1, 2].set_xlabel('Average Normalized Score')
    
    plt.tight_layout()
    plt.savefig('graphics\\feature_importance_analysis.png', dpi=300, bbox_inches='tight')
    print("Feature importance analysis saved as 'feature_importance_analysis.png'")
    
    # Print top 5 features from combined analysis
    print("\n=== TOP 5 MOST IMPORTANT FEATURES (Combined Analysis) ===")
    top_features = combined_scores.tail(5)
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        print(f"{i}. {row['feature']}: {row['avg_score']:.3f}")

def k_important_features(dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance, top_k=5):
    # Normalize and combine scores (same as feature_importance.py)
    methods = ['dt', 'rf_gini', 'rf_logloss', 'lr', 'f']
    importance_dfs = [dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance]
    importance_cols = ['importance', 'importance', 'importance', 'abs_coefficient', 'f_score']
    
    combined_scores = pd.DataFrame({'feature': dt_importance['feature']})
    
    for method, df, col in zip(methods, importance_dfs, importance_cols):
        # Normalize to 0-1 scale
        normalized = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
        combined_scores[method] = normalized.values
    
    # Calculate average ranking
    combined_scores['avg_score'] = combined_scores[methods].mean(axis=1)
    combined_scores = combined_scores.sort_values('avg_score', ascending=False)
    
    return combined_scores.head(top_k)

if __name__ == "__main__":
    X, y = load_data()

    dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance = analyze_feature_importance(X, y)

    # Create visualization
    create_feature_importance_plots(dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance)

    # k_important_features(dt_importance, rf_gini_importance, rf_logloss_importance, lr_importance, f_importance, top_k=2)