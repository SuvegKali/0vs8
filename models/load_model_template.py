
# Template code to load the model in your Streamlit app:

import pickle
import json

def load_model_and_metadata(model_path="models/robust_digit_classifier.pkl", 
                           metadata_path="models/robust_digit_classifier_metadata.json"):
    """Load the trained model and its metadata"""

    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    return model, metadata

# Usage:
# model, metadata = load_model_and_metadata()
# prediction = model.predict(preprocessed_image_features)
