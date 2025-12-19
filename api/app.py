from flask import Flask, request, jsonify
import sys
import os

# 1. Path Setup
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from src.predict import SpamClassifier
except ImportError as e:
    print(f"Import Error: {e}. Ensure you are running the script from the project root.")
    sys.exit(1)

app = Flask(__name__)

# 2. Global Initialization
try:
    classifier = SpamClassifier()
    print("Neuro-Fuzzy Models loaded successfully.")
except Exception as e:
    print(f"Critical Error loading models: {e}")
    classifier = None

# 3. Routes
@app.route('/')
def home():
    return """
    <h1>Neuro-Fuzzy Spam Classification API</h1>
    <p>Status: <b>Online</b></p>
    <p>To test in browser, visit: <code>/predict?text=Win money now!</code></p>
    """

@app.route('/predict', methods=['GET', 'POST'])
def predict_spam():
    if classifier is None:
        return jsonify({"error": "System Error: Models not found"}), 500

    # Try to get text from URL (for Browser GET) or JSON (for Script POST)
    user_text = request.args.get('text')  # Checks ?text=...
    if not user_text and request.is_json:
        data = request.get_json()
        user_text = data.get('text')

    if not user_text:
        return jsonify({
            "error": "Missing Input",
            "message": "Provide text via JSON {'text': '...'} or URL ?text=..."
        }), 400

    try:
        result = classifier.classify(user_text)
        return jsonify({
            "status": "success",
            "method_used": request.method,
            "data": result
        }), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)