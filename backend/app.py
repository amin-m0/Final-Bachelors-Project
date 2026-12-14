from flask import Flask, request, render_template, jsonify
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
from werkzeug.utils import secure_filename
import json
import pandas as pd
from flask_cors import CORS

from flask_cors import CORS

from flask_cors import CORS



FEEDBACK_DIR = r'C:\Users\amina\OneDrive\Desktop\project\backend\feedback_data'
FEEDBACK_CSV_PATH = os.path.join(FEEDBACK_DIR, 'user_feedback.csv')

if not os.path.exists(FEEDBACK_CSV_PATH):
    pd.DataFrame(columns=['image', 'predicted_labels', 'actual_labels', 'feedback']).to_csv(FEEDBACK_CSV_PATH, index=False)

app = Flask(__name__)
CORS(app)  
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion','Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule',
               'Pneumonia', 'Pneumothorax', 'Pleural_Thickening']

MODEL_PATH = r'C:\Users\amina\OneDrive\Desktop\fine_tuned_model.pth'  # c:\Users\amina\OneDrive\Desktop\project\backend\models\optimal_thresholds.npy
#C:\Users\amina\OneDrive\Desktop\fine_tuned_model.pth
# c:\Users\amina\OneDrive\Desktop\project\backend\models\enhanced_efficientnet_chest_xray.pth
THRESHOLDS_PATH = r'c:\Users\amina\OneDrive\Desktop\project\backend\models\optimal_thresholds.npy'  # Update this path
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'dicom'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = None
optimal_thresholds = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_model(num_classes=14):
    model = models.efficientnet_b2(weights=None)  
    num_features = model.classifier[1].in_features
    
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    
    return model

def load_model():
    #trained model
    global model, optimal_thresholds
    
    try:
        # Load model
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model = create_model(num_classes=14)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        if os.path.exists(THRESHOLDS_PATH):
            optimal_thresholds = np.load(THRESHOLDS_PATH)
        else:
            print("optimal_thresholds.npy not found — using default threshold of 0.5 for all classes.")
            optimal_thresholds = np.full(14, 0.5)

            
        print(f"Model loaded successfully on {device}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def get_prediction_transform():
    return transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
    ])

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
def generate_synthetic_heatmap_regions(predictions):
    regions = []
    disease_patterns = {
        "Pneumonia": [(0.2, 0.3, 0.25, 0.3), (0.55, 0.25, 0.3, 0.35)],
        "Atelectasis": [(0.15, 0.2, 0.2, 0.4), (0.65, 0.15, 0.2, 0.45)],
        "Cardiomegaly": [(0.35, 0.4, 0.3, 0.35)],
        "Consolidation": [(0.25, 0.2, 0.2, 0.3), (0.55, 0.3, 0.25, 0.25)],
        "Edema": [(0.2, 0.15, 0.6, 0.7)],
        "Effusion": [(0.1, 0.6, 0.35, 0.3), (0.55, 0.65, 0.35, 0.25)],
        "Emphysema": [(0.15, 0.1, 0.7, 0.8)],
        "Mass": [(0.3, 0.25, 0.15, 0.2)],
        "Nodule": [(0.4, 0.3, 0.08, 0.1)],
        "Pneumothorax": [(0.1, 0.1, 0.3, 0.6), (0.6, 0.15, 0.3, 0.55)]
    }

    for i, item in enumerate(predictions):
        if item["predicted"] and item["probability"] > 0.3:
            disease = item["disease"]
            prob = item["probability"]
            patterns = disease_patterns.get(disease, [(0.3, 0.3, 0.4, 0.4)])

            for (x, y, w, h) in patterns:
                offset = 0.05
                regions.append({
                    "disease": disease,
                    "confidence": prob,
                    "x": max(0, x + (np.random.rand() - 0.5) * offset),
                    "y": max(0, y + (np.random.rand() - 0.5) * offset),
                    "width": w + (np.random.rand() - 0.5) * 0.1,
                    "height": h + (np.random.rand() - 0.5) * 0.1,
                    "intensity": prob * (0.8 + np.random.rand() * 0.4)
                })

    return regions

def predict_image(image_path):
    try:
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        transform = get_prediction_transform()
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.sigmoid(outputs).cpu().numpy()[0]
        
        predictions = probabilities > optimal_thresholds
        
        results = []
        for i, (class_name, prob, pred) in enumerate(zip(CLASS_NAMES, probabilities, predictions)):
            results.append({
                'disease': class_name,
                'probability': float(prob),
                'predicted': bool(pred),
                'confidence': float(prob) if pred else float(1 - prob)
            })
        
        results.sort(key=lambda x: x['probability'], reverse=True)
        heatmap_regions = generate_synthetic_heatmap_regions(results)

        positive_predictions = [r for r in results if r['predicted']]
        
        if positive_predictions:
            status = "Abnormalities Detected"
            primary_finding = positive_predictions[0]['disease']
        else:
            status = "No Significant Abnormalities"
            primary_finding = "Normal"
        
        return {
            'status': status,
            'primary_finding': primary_finding,
            'detailed_results': results,
            'num_abnormalities': len(positive_predictions),
            'heatmap_regions': heatmap_regions
        }
        
    except Exception as e:
        print(f" Prediction error: {e}")
        return {'error': str(e)}


@app.route('/')
def index():
    return jsonify({'message': 'Flask API is working'})


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        import uuid
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"  
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        result = predict_image(filepath)
        
        try:
            os.remove(filepath)
        except:
            pass
        
        return jsonify(result)
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device)
    })
@app.route('/feedback', methods=['POST'])
def feedback():
    file = request.files.get('file')
    actual_labels = request.form.get('actual_labels') 
    predicted_labels = request.form.get('predicted_labels')  

    if not file or not actual_labels:
        return jsonify({'error': 'Missing file or actual_labels'}), 400

    filename = secure_filename(file.filename)
    feedback_dir = os.path.join(FEEDBACK_DIR, 'incorrect')
    os.makedirs(feedback_dir, exist_ok=True)
    saved_path = os.path.join(feedback_dir, filename)
    file.save(saved_path)

    feedback_data = pd.read_csv(FEEDBACK_CSV_PATH)
    feedback_data = pd.concat([
        feedback_data,
        pd.DataFrame([{
    'image': saved_path,
    'filename': filename,
    'labels': actual_labels,
    'actual_labels': actual_labels,  
    'predicted_labels': predicted_labels,
    'feedback': 'incorrect'
}])

    ])
    feedback_data.to_csv(FEEDBACK_CSV_PATH, index=False)

    corrected_dir = os.path.join('feedback_data', 'incorrect')
    os.makedirs(corrected_dir, exist_ok=True)
    corrected_path = os.path.join(feedback_dir, 'corrected_labels.csv')

    corrected_row = pd.DataFrame([{
    'filename': filename,
    'labels': actual_labels
}])
    if os.path.exists(corrected_path):
        existing = pd.read_csv(corrected_path)
        updated = pd.concat([existing, corrected_row])
        updated = updated.drop_duplicates(subset='filename', keep='last') 

    else:
        updated = corrected_row
    updated.to_csv(corrected_path, index=False)




    return jsonify({'message': 'Feedback saved successfully'}), 200


if __name__ == '__main__':
  
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model.")

