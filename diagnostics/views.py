import os
import joblib
import pandas as pd
from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.conf import settings

# Load models and results on startup
MODELS_DIR = os.path.join(settings.BASE_DIR, 'ml', 'models')
ACCURACY_RESULTS = joblib.load(os.path.join(MODELS_DIR, 'accuracy_results.joblib'))

MODELS = {
    'logistic_regression': joblib.load(os.path.join(MODELS_DIR, 'logistic_regression.joblib')),
    'random_forest': joblib.load(os.path.join(MODELS_DIR, 'random_forest.joblib')),
    'svm': joblib.load(os.path.join(MODELS_DIR, 'svm.joblib')),
    'knn': joblib.load(os.path.join(MODELS_DIR, 'knn.joblib')),
}

@login_required
def home_view(request):
    return render(request, 'diagnostics/home.html')

@login_required
def predict_view(request):
    if request.method == 'POST':
        # Collect data from form
        data = {
            'age': float(request.POST.get('age')),
            'gender': request.POST.get('gender'),
            'sleep_quality_index': float(request.POST.get('sleep_quality_index')),
            'brain_fog_level': float(request.POST.get('brain_fog_level')),
            'physical_pain_score': float(request.POST.get('physical_pain_score')),
            'stress_level': float(request.POST.get('stress_level')),
            'depression_phq9_score': float(request.POST.get('depression_phq9_score')),
            'fatigue_severity_scale_score': float(request.POST.get('fatigue_severity_scale_score')),
            'pem_duration_hours': float(request.POST.get('pem_duration_hours')),
            'hours_of_sleep_per_night': float(request.POST.get('hours_of_sleep_per_night')),
            'pem_present': int(request.POST.get('pem_present')),
            'work_status': request.POST.get('work_status'),
            'social_activity_level': request.POST.get('social_activity_level'),
            'exercise_frequency': request.POST.get('exercise_frequency'),
            'meditation_or_mindfulness': request.POST.get('meditation_or_mindfulness'),
        }
        
        # Create DataFrame for prediction
        input_df = pd.DataFrame([data])
        
        # Get predictions from all models
        predictions = {}
        for name, model in MODELS.items():
            pred = model.predict(input_df)[0]
            display_name = name.replace('_', ' ').title()
            predictions[display_name] = pred
            
        # Determine best model (highest accuracy from training)
        best_model_name = max(ACCURACY_RESULTS, key=ACCURACY_RESULTS.get)
        final_prediction = predictions[best_model_name]
        
        context = {
            'predictions': predictions,
            'accuracies': ACCURACY_RESULTS,
            'best_model': best_model_name,
            'final_prediction': final_prediction,
            'input_data': data
        }
        return render(request, 'diagnostics/result.html', context)
        
    return render(request, 'diagnostics/predict_form.html')
