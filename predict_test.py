import tensorflow as tf
import numpy as np
from PIL import Image

# -----------------------------
# Load your trained model
# -----------------------------
model = tf.keras.models.load_model("fruits_detection.h5", compile=False)

# Fruit labels (must match your dataset classes order)
class_names = [
    'Apple', 'Banana', 'Grapes', 'Kiwi', 'Lemon',
    'Mango', 'Orange', 'Pear', 'Pineapple',
    'Pomegranate', 'Watermelon'
]
# -----------------------------
# Load a dummy test image
# -----------------------------
# Example: put a test image in your project folder as "test.jpg"
image_path = "test.jpg"
image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))   # resize to model input

# Convert to array
img_array = np.array(image) / 255.0
img_array = np.expand_dims(img_array, axis=0)  # batch of 1
print("Model output shape:", model.output_shape)


# -----------------------------
# Make Prediction
# -----------------------------
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

# -----------------------------
# Print Result
# -----------------------------
predicted_class = class_names[np.argmax(score)]
confidence = 100 * np.max(score)

print(f"✅ Prediction: {predicted_class} ({confidence:.2f}% confidence)")
