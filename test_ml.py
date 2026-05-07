import os
import joblib
import pandas as pd
import django
from django.conf import settings

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'jeevan_project.settings')
django.setup()

from diagnostics.views import MODELS, ACCURACY_RESULTS

def test_prediction():
    test_data = {
        'age': 45.0,
        'gender': 'Female',
        'sleep_quality_index': 3.0,
        'brain_fog_level': 8.0,
        'physical_pain_score': 7.0,
        'stress_level': 6.0,
        'depression_phq9_score': 15.0,
        'fatigue_severity_scale_score': 8.5,
        'pem_duration_hours': 48.0,
        'hours_of_sleep_per_night': 5.0,
        'pem_present': 1,
        'work_status': 'Not working',
        'social_activity_level': 'Low',
        'exercise_frequency': 'Rarely',
        'meditation_or_mindfulness': 'No',
    }
    
    input_df = pd.DataFrame([test_data])
    
    print("Testing predictions...")
    for name, model in MODELS.items():
        pred = model.predict(input_df)[0]
        print(f"{name}: {pred}")
        
    best_model_name = max(ACCURACY_RESULTS, key=ACCURACY_RESULTS.get)
    print(f"\nBest Model: {best_model_name}")
    print(f"Accuracy: {ACCURACY_RESULTS[best_model_name]:.4f}")

if __name__ == "__main__":
    test_prediction()
