# src/test_inference.py
import tensorflow as tf
from tensorflow import keras
import numpy as np

# Load the saved model
model_path = "../model/saved_model"
model = keras.models.load_model(model_path)

# Dummy input for testing (e.g., first 5 MNIST images)
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test / 255.0
sample_images = x_test[:5]

# Predict
predictions = model.predict(sample_images)
predicted_labels = np.argmax(predictions, axis=1)

print("Predicted labels:", predicted_labels)
