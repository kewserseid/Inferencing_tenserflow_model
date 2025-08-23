# src/test_inference.py
import tensorflow as tf
from tensorflow import keras
import numpy as np


# test_inference_requests.py
import json
import numpy as np
import requests
from tensorflow import keras

# Load sample data
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test / 255.0
sample = x_test[:1].tolist()

# Build request JSON
data = json.dumps({"instances": sample})
headers = {"content-type": "application/json"}

# Send request to TF Serving (make sure it's running on localhost:8501)
url = "http://localhost:8501/v1/models/fashion_model:predict"
response = requests.post(url, data=data, headers=headers)

predictions = json.loads(response.text)["predictions"]
predicted_label = np.argmax(predictions[0])

print(f"Predicted: {predicted_label}, Actual: {y_test[0]}")


# # Load the saved model
# model_path = "../model/saved_model"
# model = keras.models.load_model(model_path)

# # Dummy input for testing (e.g., first 5 MNIST images)
# (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
# x_test = x_test / 255.0
# sample_images = x_test[:5]

# # Predict
# predictions = model.predict(sample_images)
# predicted_labels = np.argmax(predictions, axis=1)

# print("Predicted labels:", predicted_labels)
