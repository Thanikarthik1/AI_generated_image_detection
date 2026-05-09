# evaluate.py
import tensorflow as tf
import numpy as np

# Load your model
model = tf.keras.models.load_model('models/ai_detector.h5')
test_ds = tf.keras.utils.image_dataset_from_directory('data/test', image_size=(32, 32), batch_size=64, label_mode='binary')

# Get loss and accuracy
loss, acc = model.evaluate(test_ds)
print(f"Final Test Accuracy: {acc*100:.2f}%")