import os
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from cv_engine import align_and_compare

app = Flask(__name__)

# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/compare', methods=['POST'])
def compare_images():
    print("[SERVER] /api/compare endpoint hit.")
    # Check if both files are present in the request
    if 'baselineImage' not in request.files or 'currentImage' not in request.files:
        return jsonify({"error": "Missing image files"}), 400

    baseline_file = request.files['baselineImage']
    current_file = request.files['currentImage']
    mode = request.form.get('analysis_mode', 'damage') # Get analysis mode, default to 'damage'

    # Check if filenames are valid
    if baseline_file.filename == '' or current_file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not (allowed_file(baseline_file.filename) and allowed_file(current_file.filename)):
        return jsonify({"error": "Invalid file type. Only images allowed."}), 400

    try:
        # Securely save files
        baseline_filename = secure_filename(baseline_file.filename)
        current_filename = secure_filename(current_file.filename)
        
        baseline_path = os.path.join(app.config['UPLOAD_FOLDER'], f"baseline_{baseline_filename}")
        current_path = os.path.join(app.config['UPLOAD_FOLDER'], f"current_{current_filename}")
        
        baseline_file.save(baseline_path)
        current_file.save(current_path)
        print(f"[SERVER] Files saved: {baseline_path}, {current_path}")

        # Call the CV engine to align, compare, and classify
        print(f"[SERVER] Calling CV engine with mode: {mode}")
        result = align_and_compare(baseline_path, current_path, mode)

        return jsonify(result), 200

    except Exception as e:
        print(f"[SERVER] An error occurred: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)