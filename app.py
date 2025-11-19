import os
import random
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, session
from flask_pymongo import PyMongo
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_bcrypt import Bcrypt
from werkzeug.utils import secure_filename
from bson import ObjectId
from dotenv import load_dotenv
import datetime

# --- NEW: Imports for AI Model ---
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
# ---------------------------------

# Load environment variables (for MONGO_URI)
load_dotenv()

# --- Configuration ---
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "a_very_secret_key_fallback_12345")
app.config["MONGO_URI"] = os.environ.get("MONGO_URI")

if not app.config["MONGO_URI"]:
    raise ValueError("MONGO_URI environment variable not set. Please create a .env file.")

# --- Database & Extensions Setup ---
mongo = PyMongo(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = "/"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"

# --- NEW: Load the AI Model ---
# We load the model once when the app starts for efficiency.
# Make sure 'best_binary_classification_model.h5' is in the same directory.
try:
    MODEL_PATH = 'best_binary_classification_model.h5'
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"--- Model '{MODEL_PATH}' loaded successfully! ---")
except Exception as e:
    print(f"!!! ERROR: Could not load model. Check path. {e} !!!")
    model = None
# -------------------------------

# --- User Model for Flask-Login ---
class User(UserMixin):
    """User model for session management."""
    def __init__(self, user_data):
        self.id = str(user_data["_id"])
        self.email = user_data["email"]
        self.name = user_data["name"]
        self.mobile = user_data.get("mobile")
        self.address = user_data.get("address")
        self.city = user_data.get("city")
        self.zipcode = user_data.get("zipcode")
        self._mongo_data = user_data

    def get_id(self):
        return self.id

@login_manager.user_loader
def load_user(user_id):
    """Loads a user from the DB for the session."""
    user_data = mongo.db.users.find_one({"_id": ObjectId(user_id)})
    return User(user_data) if user_data else None

# --- Configuration for Image Uploads ---
UPLOAD_FOLDER = 'static/uploads' 
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ==============================================================================
#  AUTHENTICATION ROUTES (Login, Signup, Logout)
# ==============================================================================

@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return render_template("home.html")

@app.route("/signup", methods=["POST"])
def signup():
    try:
        name = request.form.get("fullName")
        email = request.form.get("email").lower()
        mobile = request.form.get("mobileNumber")
        password = request.form.get("password")

        if mongo.db.users.find_one({"email": email}):
            return jsonify({"error": "Email address already in use."}), 400

        hashed_password = bcrypt.generate_password_hash(password).decode("utf-8")

        mongo.db.users.insert_one({
            "name": name,
            "email": email,
            "mobile": mobile,
            "password": hashed_password,
            "address": "",
            "city": "",
            "zipcode": ""
        })
        
        return jsonify({"message": "Signup successful! Please log in."}), 201
    except Exception as e:
        print(f"Error in /signup: {e}")
        return jsonify({"error": "An error occurred during signup."}), 500

@app.route("/login", methods=["POST"])
def login():
    try:
        email_or_mobile = request.form.get("email_mobile").lower()
        password = request.form.get("password")

        user_data = mongo.db.users.find_one({
            "$or": [{"email": email_or_mobile}, {"mobile": email_or_mobile}]
        })

        if user_data and bcrypt.check_password_hash(user_data["password"], password):
            user_obj = User(user_data)
            login_user(user_obj, remember=True)
            return jsonify({"redirect_url": url_for("dashboard")}), 200
        else:
            return jsonify({"error": "Invalid email/mobile or password."}), 401
    except Exception as e:
        print(f"Error in /login: {e}")
        return jsonify({"error": "An error occurred during login."}), 500

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("home"))

# ==============================================================================
#  DASHBOARD & MAIN APP ROUTES
# ==============================================================================

@app.route("/dashboard")
@login_required
def dashboard():
    scan_count = mongo.db.scans.count_documents({"user_id": ObjectId(current_user.id)})
    return render_template(
        "index.html", 
        user_name=current_user.name, 
        scan_count=scan_count
    )

@app.route("/history")
@login_required
def history():
    scans = mongo.db.scans.find(
        {"user_id": ObjectId(current_user.id)}
    ).sort("scanned_at", -1)
    return render_template("history.html", scans=list(scans))

@app.route("/profile")
@login_required
def profile():
    return render_template("profile.html", user=current_user._mongo_data)

@app.route("/update_profile", methods=["POST"])
@login_required
def update_profile():
    try:
        name = request.form.get("name")
        email = request.form.get("email").lower()
        mobile = request.form.get("mobile")
        address = request.form.get("address")
        city = request.form.get("city")
        zipcode = request.form.get("zipcode")

        if email != current_user.email and mongo.db.users.find_one({"email": email}):
            flash("Email address is already in use by another account.", "danger")
            return redirect(url_for("profile"))

        mongo.db.users.update_one(
            {"_id": ObjectId(current_user.id)},
            {"$set": {
                "name": name,
                "email": email,
                "mobile": mobile,
                "address": address,
                "city": city,
                "zipcode": zipcode
            }}
        )
        
        flash("Profile updated successfully!", "success")
    except Exception as e:
        print(f"Error in /update_profile: {e}")
        flash("An error occurred while updating your profile.", "danger")
        
    return redirect(url_for("profile"))

@app.route("/settings")
@login_required
def settings():
    return render_template("settings.html")

# ==============================================================================
#  AI DOCTOR ROUTE
# ==============================================================================
@app.route("/ai_doctor")
@login_required
def ai_doctor():
    return render_template("ai_doctor.html")

@app.route("/api/gemini_key")
@login_required
def get_gemini_key():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return jsonify({"error": "API key not configured on server."}), 500
    return jsonify({"apiKey": key})

# ==============================================================================
#  AI ANALYSIS & PREDICTION API
# ==============================================================================

# --- MODIFIED: This function now uses your real AI model ---
def get_model_prediction(image_path):
    """
    Runs the REAL AI model on the uploaded image.
    Matches the preprocessing from your training script.
    """
    if model is None:
        return "Error", 0, "Model is not loaded. Please check server logs."

    try:
        # 1. Load the image, resizing to 224x224
        img = image.load_img(image_path, target_size=(224, 224))
        
        # 2. Convert to array
        img_array = image.img_to_array(img)
        
        # 3. Normalize (as done in your training script)
        img_array = img_array / 255.0
        
        # 4. Expand dimensions to create a "batch" of 1
        img_batch = np.expand_dims(img_array, axis=0)
        
        # 5. Get prediction (will be a value between 0 and 1)
        prediction_raw = model.predict(img_batch)
        
        # Get the scalar value from the prediction
        score_raw = float(prediction_raw[0][0])
        
        # --- Interpret the result ---
        # Your model was trained with:
        # 0 = Normal Spine
        # 1 = Degenerative Spine
        
        ai_doctor_note = "\n\nNote: If you have minor doubts, you can consult our AI Doctor for clarification."
        threshold = 0.5 # Standard for binary classification
        
        if score_raw > threshold:
            classification = "Degenerative Spine"
            # Score is the model's confidence in degeneration
            score_percent = int(score_raw * 100) 
            suggestions = f"Degeneration detected with {score_percent}% confidence. Suggestion: Take 7-10 days of rest. Avoid heavy lifting. Consult a physical therapist." + ai_doctor_note
        else:
            classification = "Normal Spine"
            # Score is the model's probability of degeneration
            score_percent = int(score_raw * 100) 
            suggestions = f"Spine appears normal (degeneration probability: {score_percent}%). Continue healthy habits." + ai_doctor_note
            
        return classification, score_percent, suggestions

    except Exception as e:
        print(f"Error during prediction: {e}")
        return "Error", 0, f"An error occurred during AI analysis: {e}"

# --- MODIFIED: This route now calls the REAL prediction function ---
@app.route("/predict", methods=["POST"])
@login_required
def handle_prediction():
    """
    Handles the image upload, runs the REAL model, and saves to history.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request.'}), 400
    
    file = request.files['file']
    
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type or no file selected.'}), 400
        
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        unique_filename = f"{timestamp}_{filename}"
        
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(image_path)
        
        image_url = url_for('static', filename=f'uploads/{unique_filename}')
        
        # --- MODIFIED: Run the REAL classification ---
        classification, score, suggestions = get_model_prediction(image_path)
        # ----------------------------------------------
        
        # Check if model failed
        if classification == "Error":
             return jsonify({'error': suggestions}), 500

        # --- Save to MongoDB History ---
        scan_record = {
            "user_id": ObjectId(current_user.id),
            "filename": unique_filename,
            "image_url": image_url,
            "classification": classification,
            "score": score, # This is now the real score (0-100)
            "suggestions": suggestions,
            "scanned_at": datetime.datetime.utcnow()
        }
        mongo.db.scans.insert_one(scan_record)
        
        # --- Send the result back to the web page ---
        return jsonify({
            'classification': classification,
            'score': score,
            'suggestions': suggestions,
            'image_url': image_url
        })
            
    except Exception as e:
        print(f"Error in /predict: {e}")
        return jsonify({'error': 'Error processing the image.'}), 500

# --- Run the App ---
if __name__ == '__main__':
    # Setting use_reloader=False is sometimes needed when loading
    # a Keras model globally, but try with debug=True first.
    app.run(debug=True)