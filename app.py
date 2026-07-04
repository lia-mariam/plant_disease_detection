import os
import json
import uuid
import threading
import traceback
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Import local helpers
from model_helper import DiseasePredictor

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = os.path.join('static', 'uploads')
HISTORY_FILE = 'history.json'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB max upload

# Initialize disease predictor
predictor = DiseasePredictor()

# Thread-safe training status tracker
training_lock = threading.Lock()
TRAINING_STATUS = {
    "status": "idle", # idle, training, completed, failed
    "message": "Model is ready to train or run.",
    "start_time": None,
    "end_time": None,
    "error": None
}

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join('static', 'img'), exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_history():
    """Loads prediction history from history.json."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(history_list):
    """Saves prediction history list to history.json."""
    try:
        with open(HISTORY_FILE, 'w') as f:
            json.dump(history_list, f, indent=4)
    except Exception as e:
        print(f"Failed to write history file: {e}")

def run_training_job():
    """Asynchronous target for training the Keras CNN."""
    global TRAINING_STATUS
    with training_lock:
        TRAINING_STATUS["status"] = "training"
        TRAINING_STATUS["message"] = "Generating synthetic dataset and training model. This will take a moment..."
        TRAINING_STATUS["start_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        TRAINING_STATUS["error"] = None
        
    try:
        import train
        # Execute training pipeline
        train.main()
        
        # Reload predictor model now that it's trained
        predictor.load_model()
        
        with training_lock:
            TRAINING_STATUS["status"] = "completed"
            TRAINING_STATUS["message"] = "Model trained successfully! The live model is now active."
            TRAINING_STATUS["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        tb = traceback.format_exc()
        print(f"Training failed: {tb}")
        with training_lock:
            TRAINING_STATUS["status"] = "failed"
            TRAINING_STATUS["message"] = f"Training failed: {str(e)}"
            TRAINING_STATUS["error"] = tb
            TRAINING_STATUS["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@app.route('/')
def home():
    """Renders the main dashboard."""
    # Check if a custom model is trained and active
    model_trained = not predictor.is_fallback
    has_history = len(load_history()) > 0
    return render_template('index.html', model_trained=model_trained, has_history=has_history)

@app.route('/predict', methods=['POST'])
def predict_image():
    """Accepts image upload, runs disease prediction, and logs transaction."""
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400
        
    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Invalid file type. Supported types: JPG, JPEG, PNG, WEBP"}), 400
        
    try:
        # Save file securely with a unique identifier prefix
        original_fn = secure_filename(file.filename)
        unique_fn = f"{uuid.uuid4().hex[:10]}_{original_fn}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_fn)
        file.save(file_path)
        
        # Run prediction
        predicted_class, confidence, top_preds = predictor.predict(file_path, original_fn)
        details = predictor.get_details(predicted_class)
        
        # Format confidence display string
        confidence_pct = f"{confidence * 100:.1f}%"
        
        # URL path for frontend representation
        web_file_path = f"/static/uploads/{unique_fn}"
        
        # Save prediction entry into history
        history_entry = {
            "id": uuid.uuid4().hex[:12],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": original_fn,
            "filepath": web_file_path,
            "crop": details["crop"],
            "disease": details["disease"],
            "confidence": confidence_pct,
            "predicted_class": predicted_class,
            "details": details
        }
        
        history = load_history()
        history.insert(0, history_entry) # Put newest on top
        save_history(history[:50]) # Restrict history log to last 50 queries
        
        return jsonify({
            "success": True,
            "prediction": history_entry,
            "top_predictions": [{"class": c, "percentage": f"{p*100:.1f}%", "value": p} for c, p in top_preds],
            "is_fallback": predictor.is_fallback
        })
        
    except Exception as e:
        print(f"Error handling prediction request: {traceback.format_exc()}")
        return jsonify({"success": False, "error": f"Internal Server Error: {str(e)}"}), 500

@app.route('/history', methods=['GET'])
def get_prediction_history():
    """Returns the list of past leaf scans."""
    return jsonify(load_history())

@app.route('/clear_history', methods=['POST'])
def clear_prediction_history():
    """Clears the history ledger."""
    save_history([])
    # Optionally remove files inside uploads to keep disk clean
    for filename in os.listdir(UPLOAD_FOLDER):
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}: {e}")
    return jsonify({"success": True})

@app.route('/train', methods=['POST'])
def start_model_training():
    """Triggers asynchronous CNN training thread."""
    global TRAINING_STATUS
    
    with training_lock:
        if TRAINING_STATUS["status"] == "training":
            return jsonify({"success": False, "error": "Training is already in progress."}), 400
            
    # Launch training thread
    thread = threading.Thread(target=run_training_job)
    thread.start()
    
    return jsonify({"success": True, "message": "Training job initiated in the background."})

@app.route('/train_status', methods=['GET'])
def get_training_status():
    """Retrieves current background training process metrics."""
    global TRAINING_STATUS
    with training_lock:
        # Check if plot image was created to send URL
        has_plot = os.path.exists(os.path.join("static", "img", "training_plot.png"))
        status_copy = TRAINING_STATUS.copy()
        status_copy["has_plot"] = has_plot
        return jsonify(status_copy)

if __name__ == '__main__':
    # Start server locally on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
