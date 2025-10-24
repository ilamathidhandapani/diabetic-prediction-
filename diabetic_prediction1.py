import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from datetime import datetime

# Configuration
MODEL_FILE = 'diabetes_model.pkl'
PATIENT_RECORDS_FILE = 'patient_records.csv'

class DiabetesPredictor:
    def __init__(self):
        self.model = self.load_or_train_model()
        self.initialize_records_file()
    
    def load_or_train_model(self):
        """Load existing model or train a new one"""
        if os.path.exists(MODEL_FILE):
            print("Loading existing model...")
            return joblib.load(MODEL_FILE)
        else:
            print("Training new model...")
            return self.train_model()
    
    def train_model(self):
        
        """Train and save a new model"""
        # Example dataset (replace with your actual data)
        data = {
            'Pregnancies': [6,1,8,1,0,5,3,10,2,8],
            'Glucose': [148,85,183,89,137,116,78,115,197,125],
            'BloodPressure': [72,66,64,66,40,74,50,0,70,96],
            'SkinThickness': [35,29,0,23,35,0,32,0,45,0],
            'Insulin': [0,0,0,94,168,0,88,0,543,0],
            'BMI': [33.6,26.6,23.3,28.1,43.1,25.6,31.0,35.3,30.5,0],
            'DiabetesPedigreeFunction': [0.627,0.351,0.672,0.167,2.288,0.201,0.248,0.134,0.158,0.232],
            'Age': [50,31,32,21,33,30,26,29,53,54],
            'Outcome': [1,0,1,0,1,0,1,0,1,1]
        }
        df = pd.DataFrame(data)
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        
        model = RandomForestClassifier(n_estimators=100)
        model.fit(X, y)
        joblib.dump(model, MODEL_FILE)
        return model
    
    def initialize_records_file(self):
        """Create patient records file if it doesn't exist"""
        if not os.path.exists(PATIENT_RECORDS_FILE):
            columns = [
                'Timestamp', 'Pregnancies', 'Glucose', 'BloodPressure',
                'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction',
                'Age', 'Prediction', 'Probability', 'Recommended_Doctor'
            ]
            pd.DataFrame(columns=columns).to_csv(PATIENT_RECORDS_FILE, index=False)
    
    def get_patient_input(self):
        """Collect and validate patient data"""
        print("\n" + "="*40)
        print(" DIABETES RISK ASSESSMENT SYSTEM ")
        print("="*40 + "\n")
        
        def get_float(prompt, min_val=0, max_val=300):
            while True:
                try:
                    value = float(input(prompt))
                    if min_val <= value <= max_val:
                        return value
                    print(f"Value must be between {min_val} and {max_val}")
                except ValueError:
                    print("Please enter a valid number")
        
        return {
            'Pregnancies': get_float("Number of pregnancies (0 if male): ", 0, 20),
            'Glucose': get_float("Fasting glucose level (mg/dL): ", 50, 300),
            'BloodPressure': get_float("Blood pressure (mmHg): ", 30, 180),
            'SkinThickness': get_float("Skin thickness (mm): ", 0, 100),
            'Insulin': get_float("Insulin level (μU/mL): ", 0, 1000),
            'BMI': get_float("Body Mass Index (kg/m²): ", 10, 70),
            'DiabetesPedigreeFunction': get_float("Diabetes pedigree function: ", 0, 3),
            'Age': get_float("Age: ", 1, 120)
        }
    
    def predict_diabetes(self, patient_data):
        """Make prediction and return results"""
        df = pd.DataFrame([patient_data])
        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0][1] * 100
        return prediction, round(probability, 1)
    
    def recommend_doctor(self, prediction, glucose):
        """Determine appropriate doctor referral"""
        if prediction == 1:  # Diabetic
            if glucose > 200:
                return "Endocrinologist (Urgent)"
            elif glucose > 160:
                return "Endocrinologist (Priority)"
            else:
                return "Endocrinologist"
        else:  # Non-diabetic
            if glucose > 140:
                return "General Physician (Pre-diabetic)"
            else:
                return "General Physician"
    
    def save_record(self, patient_data, prediction, probability, doctor):
        """Save patient record to CSV"""
        record = {
            'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            **patient_data,
            'Prediction': prediction,
            'Probability': probability,
            'Recommended_Doctor': doctor
        }
        
        pd.DataFrame([record]).to_csv(
            PATIENT_RECORDS_FILE,
            mode='a',
            header=False,
            index=False
        )
    
    def display_results(self, prediction, probability, doctor):
        """Show formatted results to user"""
        risk_level = "HIGH RISK" if prediction == 1 else "LOW RISK"
        color_code = "\033[91m" if prediction == 1 else "\033[92m"  # Red/Green
        
        print("\n" + "="*40)
        print(" ASSESSMENT RESULTS ")
        print("="*40)
        print(f"{color_code}Diabetes Risk: {risk_level}\033[0m")
        print(f"Probability: {probability}%")
        print(f"Recommended Doctor: {doctor}")
        print("="*40 + "\n")
    
    def run(self):
        """Main execution flow"""
        try:
            # Step 1: Get patient data
            patient_data = self.get_patient_input()
            
            # Step 2: Make prediction
            prediction, probability = self.predict_diabetes(patient_data)
            
            # Step 3: Get doctor recommendation
            doctor = self.recommend_doctor(prediction, patient_data['Glucose'])
            
            # Step 4: Save record
            self.save_record(patient_data, prediction, probability, doctor)
            
            # Step 5: Display results
            self.display_results(prediction, probability, doctor)
            
        except Exception as e:
            print(f"\nError: {str(e)}")
            print("Please contact system administrator.")

if __name__ == "__main__":
    predictor = DiabetesPredictor()
    while True:
        predictor.run()
        if input("Assess another patient? (y/n): ").lower() != 'y':
            print("System closed. Patient records saved to", PATIENT_RECORDS_FILE)
            break