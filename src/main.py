from utils import load_data
# from feature_importance import k_important_features
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

class HybridEnsembleSystem:
    """Hybrid ensemble system that leverages the strengths of different models"""
    
    def __init__(self):
        self.models = {
            'svm_tn_specialist': SVC(kernel='rbf', probability=True, random_state=42),  # True Negative specialist
            'lr_final_model': LogisticRegression(random_state=42, max_iter=1000)  # Best overall performance
        }
        self.is_trained = False
        self.important_features = {}
        
    def train_specialists(self, X, y):
        """Train models to specialize in different aspects"""
        
        print("=== TRAINING HYBRID ENSEMBLE SPECIALISTS ===")
        
        self.important_features['svm_tn_specialist'] = X.drop(columns=["time"]).columns
        self.important_features['lr_final_model'] = X[["time", "serum_creatinine", "ejection_fraction"]].columns
        print(f"Using final model features...")
        for name, features in self.important_features.items():
            print(f"{name}: {features.to_list()}")
        
        # Train each specialist
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X[self.important_features[name]], y)
        
        self.is_trained = True
        print("All specialists trained successfully!\n")
        
    def predict_patient(self, patient_data, patient_id=None):
        """Make prediction for a single patient using hybrid approach"""
        
        if not self.is_trained:
            raise ValueError("Models must be trained first!")
            
        # Ensure patient_data is 2D
        if patient_data.ndim == 1:
            patient_data = patient_data.reshape(1, -1)
        
        patient_df = pd.DataFrame(patient_data, columns=X.columns)
        
        predictions = {}
        probabilities = {}
        confidences = {}
        
        # SVM - True Negative Specialist (excellent at identifying survivors)
        svm_features = patient_df[self.important_features['svm_tn_specialist']]
        svm_pred = self.models['svm_tn_specialist'].predict(svm_features)[0]
        svm_proba = self.models['svm_tn_specialist'].predict_proba(svm_features)[0]
        predictions['SVM_TN_Specialist'] = svm_pred
        probabilities['SVM_TN_Specialist'] = svm_proba
        # High confidence when predicting 0 (survival)
        confidences['SVM_TN_Specialist'] = svm_proba[0] if svm_pred == 0 else svm_proba[1]
        
        # Logistic Regression - Final Model (best overall performance)
        lr_features = patient_df[self.important_features['lr_final_model']]
        lr_pred = self.models['lr_final_model'].predict(lr_features)[0]
        lr_proba = self.models['lr_final_model'].predict_proba(lr_features)[0]
        predictions['LR_Final_Model'] = lr_pred
        probabilities['LR_Final_Model'] = lr_proba
        confidences['LR_Final_Model'] = max(lr_proba)
        
        hybrid_decision = self._make_hybrid_decision(predictions, confidences, probabilities)
        
        return {
            'patient_id': patient_id,
            'individual_predictions': predictions,
            'individual_probabilities': probabilities,
            'individual_confidences': confidences,
            'hybrid_decision': hybrid_decision
        }
    
    def _make_hybrid_decision(self, predictions, confidences, probabilities):
        """Make final decision using hybrid logic"""
        
        death_vote_weight = 0
        survival_vote_weight = 0
        
        if predictions['SVM_TN_Specialist'] == 0:
            survival_vote_weight += confidences['SVM_TN_Specialist'] * 1.5  # Extra weight for TN specialist
        else:
            death_vote_weight += confidences['SVM_TN_Specialist']
        
        if predictions['LR_Final_Model'] == 1:
            death_vote_weight += confidences['LR_Final_Model'] * 2.0  # Extra weight for best model
        else:
            survival_vote_weight += confidences['LR_Final_Model'] * 2.0
        
        final_prediction = 1 if death_vote_weight > survival_vote_weight else 0
        final_confidence = max(death_vote_weight, survival_vote_weight) / (death_vote_weight + survival_vote_weight)
        
        return {
            'prediction': final_prediction,
            'confidence': final_confidence,
            'death_vote_weight': death_vote_weight,
            'survival_vote_weight': survival_vote_weight,
            'reasoning': self._generate_reasoning(predictions, confidences, final_prediction)
        }
    
    def _generate_reasoning(self, predictions, confidences, final_prediction):
        """Generate human-readable reasoning for the decision"""
        
        reasoning = []
        
        svm_conf = confidences['SVM_TN_Specialist']
        lr_conf = confidences['LR_Final_Model']
        
        if predictions['SVM_TN_Specialist'] == 0 and svm_conf > 0.8:
            reasoning.append(f"SVM specialist is highly confident ({svm_conf:.2f}) that patient will survive")
        elif predictions['SVM_TN_Specialist'] == 1:
            reasoning.append(f"SVM specialist predicts death with confidence {svm_conf:.2f}")
            
        if predictions['LR_Final_Model'] == 1 and lr_conf > 0.8:
            reasoning.append(f"Logistic Regression final model is highly confident ({lr_conf:.2f}) that patient will die")
        elif predictions['LR_Final_Model'] == 0:
            reasoning.append(f"Logistic Regression final model predicts survival with confidence {lr_conf:.2f}")
        
        consensus = sum(predictions.values()) / len(predictions)
        if consensus > 0.75:
            reasoning.append("Strong consensus among all models for death prediction")
        elif consensus < 0.25:
            reasoning.append("Strong consensus among all models for survival prediction")
        else:
            reasoning.append("Mixed consensus - hybrid decision based on confidence weighting")
            
        return reasoning

def demonstrate_hybrid_system(hybrid_system, X, y):
    """Demonstrate the hybrid system with one patient"""
    
    if hybrid_system is None:
        raise ValueError("Did not provide a system to demonstrate on.")

    print("=== HYBRID ENSEMBLE SYSTEM DEMONSTRATION ===")
    
    # Select one patient from the dataset for demonstration
    patient_idx = 42
    real_patient = X.iloc[patient_idx].values
    real_outcome = y.iloc[patient_idx]
    
    print(f"=== ANALYZING PATIENT #{patient_idx} ===")
    print(f"Patient features:")
    for feature, value in zip(X.columns, real_patient):
        print(f"  {feature}: {value}")
    print(f"Actual outcome: {'Death' if real_outcome == 1 else 'Survival'}")
    print()
    
    result = hybrid_system.predict_patient(real_patient, patient_id=patient_idx)
    
    print("=== HYBRID ENSEMBLE ANALYSIS ===")
    print("\nIndividual Specialist Predictions:")
    for specialist, pred in result['individual_predictions'].items():
        proba = result['individual_probabilities'][specialist]
        conf = result['individual_confidences'][specialist]
        outcome = "Death" if pred == 1 else "Survival"
        prob_death = proba[1]
        print(f"  {specialist}: {outcome} (Confidence: {conf:.3f}, Death Probability: {prob_death:.3f})")
    
    print(f"\n=== FINAL HYBRID DECISION ===")
    decision = result['hybrid_decision']
    final_outcome = "Death" if decision['prediction'] == 1 else "Survival"
    print(f"Prediction: {final_outcome}")
    print(f"Confidence: {decision['confidence']:.3f}")
    print(f"Death Vote Weight: {decision['death_vote_weight']:.3f}")
    print(f"Survival Vote Weight: {decision['survival_vote_weight']:.3f}")
    
    print(f"\nReasoning:")
    for reason in decision['reasoning']:
        print(f"  • {reason}")
    
    correct = "✓ CORRECT" if decision['prediction'] == real_outcome else "✗ INCORRECT"
    print(f"\nActual vs Predicted: {correct}")
    
    return result

def evaluate_hybrid_system(hybrid_system, X, y):
    """Evaluate the hybrid system on the entire dataset"""
    
    print("\n=== HYBRID SYSTEM EVALUATION ===")
    
    correct_predictions = 0
    total_predictions = len(X)
    
    for i in range(total_predictions):
        patient = X.iloc[i].values
        actual = y.iloc[i]
        
        result = hybrid_system.predict_patient(patient, patient_id=i)
        predicted = result['hybrid_decision']['prediction']
        
        if predicted == actual:
            correct_predictions += 1
    
    accuracy = correct_predictions / total_predictions
    print(f"Hybrid System Accuracy: {accuracy:.3f} ({correct_predictions}/{total_predictions})")
    
    return accuracy

if __name__ == "__main__":
    hybrid_system = HybridEnsembleSystem()
    X, y = load_data()
    hybrid_system.train_specialists(X, y)

    result = demonstrate_hybrid_system(hybrid_system, X, y)
    accuracy = evaluate_hybrid_system(hybrid_system, X, y)
    
    print(f"\n=== HYBRID SYSTEM SUMMARY ===")
    print("The hybrid ensemble system successfully combines:")
    print("• SVM specialist for identifying survivors (True Negatives)")
    print("• Logistic Regression final model (EF + SC + Time) for best overall performance")  
    print("• Weighted voting based on model confidence and specialization")
    print(f"• Overall system accuracy: {accuracy:.3f}")