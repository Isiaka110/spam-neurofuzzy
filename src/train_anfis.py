import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import joblib
import os

def build_fuzzy_system():
    """
    Creates the Fuzzy Inference System (FIS) to interpret neuro-model probabilities.
    """
    # 1. Define the Input (Antecedent) and Output (Consequent)
    # The input is the probability from the Logistic Regression (0 to 1)
    spam_prob = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'probability')
    
    # The output is the final classification score (0 to 1)
    decision = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'decision')

    # 2. Define Membership Functions (Linguistic Variables)
    # Input: Probability
    spam_prob['low'] = fuzz.trimf(spam_prob.universe, [0, 0, 0.4])
    spam_prob['medium'] = fuzz.trimf(spam_prob.universe, [0.3, 0.5, 0.7])
    spam_prob['high'] = fuzz.trimf(spam_prob.universe, [0.6, 1, 1])

    # Output: Decision
    decision['ham'] = fuzz.trimf(decision.universe, [0, 0, 0.5])
    decision['uncertain'] = fuzz.trimf(decision.universe, [0.3, 0.5, 0.7])
    decision['spam'] = fuzz.trimf(decision.universe, [0.5, 1, 1])

    # 3. Define the Rule Base
    rule1 = ctrl.Rule(spam_prob['low'], decision['ham'])
    rule2 = ctrl.Rule(spam_prob['medium'], decision['uncertain'])
    rule3 = ctrl.Rule(spam_prob['high'], decision['spam'])

    # 4. Create the Control System
    decision_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
    decision_sim = ctrl.ControlSystemSimulation(decision_ctrl)

    # 5. Save the Fuzzy Controller
    os.makedirs('models', exist_ok=True)
    joblib.dump(decision_sim, 'models/anfis_model.pkl')
    print("Fuzzy Inference System (ANFIS-inspired) saved to models/anfis_model.pkl")

if __name__ == "__main__":
    build_fuzzy_system()