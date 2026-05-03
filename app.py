import os
import numpy as np
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from keras.models import load_model
from keras.preprocessing import image
import tensorflow_hub as hub

# Initialize Flask app
app = Flask(__name__)

# Ensure the uploads directory exists
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load trained model
model = load_model('braintumor.h5', custom_objects={'KerasLayer': hub.KerasLayer})

# Function for prediction
def model_predict(img_path, model):
    test_image = image.load_img(img_path, target_size=(150, 150))
    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    result = model.predict(test_image)

    labels = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
    return labels[result.argmax()], result  # Return prediction label and probability scores

# Home page (Upload page)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            return redirect(url_for('predict', filename=filename))
    return render_template('index.html')

# Prediction result page

@app.route('/predict/<filename>', methods=['GET'])
def predict(filename):
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    preds, res = model_predict(file_path, model)

    # Convert probability scores to percentages
    data = {
        "pred": preds,
        "glioma": round(res[0][0] * 100, 2),
        "meningioma": round(res[0][1] * 100, 2),
        "notumor": round(res[0][2] * 100, 2),
        "pituitary": round(res[0][3] * 100, 2),
        "image_path": f"/static/uploads/{filename}"  # Fixing the image path for display
    }

    return render_template('result.html', data=data)

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
