from utils import load_data
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns

plt.style.use('default')
sns.set_palette("husl")

def analyze_data(X, y):
    """Comprehensive data analysis with visualizations"""
    
    # Create a combined dataframe for easier analysis
    df = X.copy()
    df['death_event'] = y
    
    print("=== DATASET OVERVIEW ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Target variable distribution:")
    print(round(y.value_counts()/y.shape[0]*100, 2).apply(lambda x: str(x) + '%'))
    print("\n" + "="*50)
    
    # 1. Basic statistics
    print("\n=== BASIC STATISTICS ===")
    print(df.describe())
    
    # 2. Missing values check
    print("\n=== MISSING VALUES ===")
    missing_values = df.isnull().sum()
    if missing_values.sum() == 0:
        print("No missing values found!")
    else:
        print(missing_values[missing_values > 0])
    
    # 3. Data types
    print("\n=== DATA TYPES ===")
    print(df.dtypes)
    
    return df

def create_visualizations(df):
    """Create comprehensive visualizations for the dataset"""
    
    # Set up the plotting area
    fig = plt.figure(figsize=(20, 24))
    
    # 1. Target variable distribution
    plt.subplot(4, 3, 1)
    death_counts = df['death_event'].value_counts()
    plt.pie(death_counts.values, labels=['Survived', 'Died'], autopct='%1.1f%%', startangle=90)
    plt.title('Death Event Distribution')
    
    # 2. Age distribution by death event
    plt.subplot(4, 3, 2)
    df.boxplot(column='age', by='death_event', ax=plt.gca())
    plt.title('Age Distribution by Death Event')
    plt.suptitle('')  # Remove automatic title
    
    # 3. Ejection fraction by death event
    plt.subplot(4, 3, 3)
    df.boxplot(column='ejection_fraction', by='death_event', ax=plt.gca())
    plt.title('Ejection Fraction by Death Event')
    plt.suptitle('')
    
    # 4. Serum creatinine by death event
    plt.subplot(4, 3, 4)
    df.boxplot(column='serum_creatinine', by='death_event', ax=plt.gca())
    plt.title('Serum Creatinine by Death Event')
    plt.suptitle('')
    
    # 5. Age histogram
    plt.subplot(4, 3, 5)
    plt.hist(df['age'], bins=20, alpha=0.7, edgecolor='black')
    plt.title('Age Distribution')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    
    # 6. Ejection fraction histogram
    plt.subplot(4, 3, 6)
    plt.hist(df['ejection_fraction'], bins=20, alpha=0.7, edgecolor='black')
    plt.title('Ejection Fraction Distribution')
    plt.xlabel('Ejection Fraction (%)')
    plt.ylabel('Frequency')
    
    # 7. Correlation heatmap
    plt.subplot(4, 3, 7)
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix')
    
    # 8. Anaemia vs Death Event
    plt.subplot(4, 3, 8)
    anaemia_death = pd.crosstab(df['anaemia'], df['death_event'])
    anaemia_death.plot(kind='bar', ax=plt.gca())
    plt.title('Anaemia vs Death Event')
    plt.xlabel('Anaemia (0=No, 1=Yes)')
    plt.ylabel('Count')
    plt.legend(['Survived', 'Died'])
    plt.xticks(rotation=0)
    
    # 9. Diabetes vs Death Event
    plt.subplot(4, 3, 9)
    diabetes_death = pd.crosstab(df['diabetes'], df['death_event'])
    diabetes_death.plot(kind='bar', ax=plt.gca())
    plt.title('Diabetes vs Death Event')
    plt.xlabel('Diabetes (0=No, 1=Yes)')
    plt.ylabel('Count')
    plt.legend(['Survived', 'Died'])
    plt.xticks(rotation=0)
    
    # 10. High blood pressure vs Death Event
    plt.subplot(4, 3, 10)
    hbp_death = pd.crosstab(df['high_blood_pressure'], df['death_event'])
    hbp_death.plot(kind='bar', ax=plt.gca())
    plt.title('High Blood Pressure vs Death Event')
    plt.xlabel('High Blood Pressure (0=No, 1=Yes)')
    plt.ylabel('Count')
    plt.legend(['Survived', 'Died'])
    plt.xticks(rotation=0)
    
    # 11. Smoking vs Death Event
    plt.subplot(4, 3, 11)
    smoking_death = pd.crosstab(df['smoking'], df['death_event'])
    smoking_death.plot(kind='bar', ax=plt.gca())
    plt.title('Smoking vs Death Event')
    plt.xlabel('Smoking (0=No, 1=Yes)')
    plt.ylabel('Count')
    plt.legend(['Survived', 'Died'])
    plt.xticks(rotation=0)
    
    # 12. Time vs Death Event
    plt.subplot(4, 3, 12)
    df.boxplot(column='time', by='death_event', ax=plt.gca())
    plt.title('Follow-up Time by Death Event')
    plt.suptitle('')
    
    plt.tight_layout()
    plt.savefig('graphics\\heart_failure_analysis.png', dpi=300, bbox_inches='tight')
    print("Main visualizations saved as 'heart_failure_analysis.png'")

def create_detailed_analysis(df):
    """Create additional detailed analysis plots"""
    
    # Create a second figure for more detailed analysis
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Scatter plot: Age vs Ejection Fraction colored by death event
    scatter = axes[0, 0].scatter(df['age'], df['ejection_fraction'], 
                                c=df['death_event'], cmap='RdYlBu_r', alpha=0.6)
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Ejection Fraction (%)')
    axes[0, 0].set_title('Age vs Ejection Fraction (colored by death event)')
    plt.colorbar(scatter, ax=axes[0, 0], label='Death Event')
    
    # 2. Scatter plot: Serum Creatinine vs Serum Sodium colored by death event
    scatter2 = axes[0, 1].scatter(df['serum_creatinine'], df['serum_sodium'], 
                                 c=df['death_event'], cmap='RdYlBu_r', alpha=0.6)
    axes[0, 1].set_xlabel('Serum Creatinine (mg/dL)')
    axes[0, 1].set_ylabel('Serum Sodium (mEq/L)')
    axes[0, 1].set_title('Serum Creatinine vs Serum Sodium (colored by death event)')
    plt.colorbar(scatter2, ax=axes[0, 1], label='Death Event')
    
    # 3. Platelets distribution by death event
    axes[1, 0].hist([df[df['death_event']==0]['platelets'], 
                     df[df['death_event']==1]['platelets']], 
                    bins=20, alpha=0.7, label=['Survived', 'Died'])
    axes[1, 0].set_xlabel('Platelets')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Platelets Distribution by Death Event')
    axes[1, 0].legend()
    
    # 4. Creatinine Phosphokinase distribution by death event
    axes[1, 1].hist([df[df['death_event']==0]['creatinine_phosphokinase'], 
                     df[df['death_event']==1]['creatinine_phosphokinase']], 
                    bins=20, alpha=0.7, label=['Survived', 'Died'])
    axes[1, 1].set_xlabel('Creatinine Phosphokinase (mcg/L)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Creatinine Phosphokinase Distribution by Death Event')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('graphics\\heart_failure_detailed_analysis.png', dpi=300, bbox_inches='tight')
    print("Detailed analysis saved as 'heart_failure_detailed_analysis.png'")

X, y = load_data()

df = analyze_data(X, y)

print("\n=== CREATING VISUALIZATIONS ===")
create_visualizations(df)

print("\n=== CREATING DETAILED ANALYSIS ===")
create_detailed_analysis(df)