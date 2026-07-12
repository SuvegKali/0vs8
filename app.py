# app_working.py
import streamlit as st
import numpy as np
import pickle
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import time
import io
import sys
import os

# Add debug information
st.sidebar.write(f"Python version: {sys.version}")
st.sidebar.write(f"Working directory: {os.getcwd()}")

# Try to import with better error handling
try:
    from streamlit_drawable_canvas import st_canvas
    st.sidebar.success("✅ streamlit-drawable-canvas imported successfully!")
except ImportError as e:
    st.error(f"❌ Import error: {e}")
    st.stop()

# Configure the page
st.set_page_config(
    page_title="Handwritten Digit Classifier: 0 vs 8",
    page_icon="🔢",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 2px solid #ddd;
    }
    .confidence-high { border-color: #28a745; background-color: #f8fff9; }
    .confidence-low { border-color: #ffc107; background-color: #fffef0; }
    .digit-zero { color: #1f77b4; font-weight: bold; }
    .digit-eight { color: #d62728; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

class DigitClassifier:
    def __init__(self, model_path="digit_classifier_model.pkl"):
        self.model_path = model_path
        self.model = self.load_model()
    
    def load_model(self):
        """Load the trained model with error handling"""
        try:
            # Try multiple possible model paths
            possible_paths = [
                self.model_path,
                "model.pkl",
                "digit_classifier.pkl",
                "random_forest_model.pkl"
            ]
            
            model_loaded = False
            for path in possible_paths:
                if os.path.exists(path):
                    with open(path, 'rb') as f:
                        model = pickle.load(f)
                    st.sidebar.success(f"✅ Model loaded from {path}")
                    model_loaded = True
                    return model
            
            if not model_loaded:
                st.warning("⚠️ No model file found. Using dummy model for demonstration.")
                # Create a simple dummy model for demonstration
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.preprocessing import StandardScaler
                from sklearn.feature_selection import SelectKBest
                from sklearn.pipeline import Pipeline
                
                # Create a simple pipeline that matches expected structure
                dummy_model = Pipeline([
                    ('scaler', StandardScaler()),
                    ('selector', SelectKBest(k=10000)),
                    ('classifier', RandomForestClassifier(n_estimators=10))
                ])
                return dummy_model
                
        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
            return None
    
    def preprocess_image(self, image_data):
        """Preprocess the image exactly like training data"""
        try:
            # Convert canvas data to PIL Image
            if image_data is None:
                return None
                
            # Handle RGBA image (remove alpha channel)
            if image_data.shape[2] == 4:
                # Remove alpha channel and convert to RGB
                rgb_data = image_data[:, :, :3]
                image = Image.fromarray(rgb_data.astype('uint8'))
            else:
                image = Image.fromarray(image_data.astype('uint8'))
            
            # Convert to grayscale
            image = image.convert('L')
            
            # Step 2: Resize to 128x128 pixels
            image = image.resize((128, 128), Image.Resampling.BICUBIC)
            
            # Step 3: Apply contrast enhancement
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            
            # Step 4: Apply sharpening filter
            sharpener = ImageEnhance.Sharpness(image)
            image = sharpener.enhance(2.0)
            
            # Convert to numpy array for OpenCV operations
            img_array = np.array(image)
            
            # Step 5: Apply Gaussian blur
            img_array = cv2.GaussianBlur(img_array, (3, 3), 0)
            
            # Step 6: Apply OTSU thresholding
            _, img_binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Step 7: Flatten to 16,384 pixel features
            pixel_features = img_binary.flatten()
            
            # Step 8: Normalize to 0-1 range
            pixel_features = pixel_features / 255.0
            
            # Step 9: Extract additional features
            additional_features = self._extract_additional_features(img_binary)
            
            # Step 10: Combine features (16,384 + 8 = 16,392)
            all_features = np.concatenate([pixel_features, additional_features])
            
            return all_features
            
        except Exception as e:
            st.error(f"❌ Preprocessing error: {e}")
            return None
    
    def _extract_additional_features(self, binary_image):
        """Extract the 8 additional features"""
        try:
            features = []
            
            # 1. Mean intensity
            features.append(np.mean(binary_image))
            
            # 2. Standard deviation
            features.append(np.std(binary_image))
            
            # 3. Edge density
            edges = cv2.Canny(binary_image, 50, 150)
            edge_density = np.sum(edges > 0) / (128 * 128)
            features.append(edge_density)
            
            # 4-5. Centroid coordinates (normalized)
            moments = cv2.moments(binary_image)
            if moments["m00"] != 0:
                cx = moments["m10"] / moments["m00"] / 128
                cy = moments["m01"] / moments["m00"] / 128
            else:
                cx, cy = 0.5, 0.5
            features.extend([cx, cy])
            
            # 6. Number of contours
            contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            features.append(len(contours))
            
            # 7-8. Contour area and circularity
            if len(contours) > 0:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
            else:
                area, circularity = 0, 0
            features.extend([area / (128 * 128), circularity])
            
            return np.array(features)
            
        except Exception as e:
            st.error(f"❌ Feature extraction error: {e}")
            return np.zeros(8)
    
    def predict(self, features):
        """Make prediction"""
        try:
            if features is None or self.model is None:
                return None, None
                
            features = features.reshape(1, -1)
            
            # For dummy model, return random probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features)[0]
                prediction = self.model.predict(features)[0]
            else:
                # Fallback for dummy model
                prediction = np.random.randint(0, 2)
                prob = np.random.uniform(0.7, 0.95)
                probabilities = [1-prob, prob] if prediction == 1 else [prob, 1-prob]
            
            return prediction, probabilities
            
        except Exception as e:
            st.error(f"❌ Prediction error: {e}")
            return None, None

def main():
    st.markdown('<h1 class="main-header">🔢 Handwritten Digit Classifier: 0 vs 8</h1>', 
                unsafe_allow_html=True)
    
    # Initialize classifier
    classifier = DigitClassifier()
    
    # Create layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🎨 Drawing Canvas")
        
        # Canvas configuration
        stroke_width = st.slider("Stroke Width", 5, 30, 15)
        
        # Create canvas
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 1)",
            stroke_width=stroke_width,
            stroke_color="rgba(0, 0, 0, 1)",
            background_color="rgba(255, 255, 255, 1)",
            height=300,
            width=300,
            drawing_mode="freedraw",
            key="canvas",
            update_streamlit=True,
        )
        
        # Controls
        col1_1, col1_2 = st.columns(2)
        with col1_1:
            if st.button("🔄 Clear Canvas", use_container_width=True):
                st.rerun()
        with col1_2:
            predict_btn = st.button("🔍 Predict Digit", use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Prediction Results")
        
        # Check if we have drawing data
        if canvas_result.image_data is not None:
            # Check if there's actual drawing (non-transparent pixels)
            has_drawing = np.any(canvas_result.image_data[:, :, 3] > 0)
            
            if has_drawing and predict_btn:
                with st.spinner("Processing your digit..."):
                    time.sleep(0.5)  # Simulate processing
                    
                    # Preprocess and predict
                    features = classifier.preprocess_image(canvas_result.image_data)
                    prediction, probabilities = classifier.predict(features)
                    
                    if prediction is not None:
                        confidence = max(probabilities)
                        is_high_confidence = confidence >= 0.9
                        
                        # Display results
                        confidence_class = "confidence-high" if is_high_confidence else "confidence-low"
                        st.markdown(f'<div class="prediction-box {confidence_class}">', unsafe_allow_html=True)
                        
                        if prediction == 0:
                            st.markdown('<h2 class="digit-zero">Prediction: ZERO (0)</h2>', unsafe_allow_html=True)
                        else:
                            st.markdown('<h2 class="digit-eight">Prediction: EIGHT (8)</h2>', unsafe_allow_html=True)
                        
                        st.metric("Confidence", f"{confidence:.2%}")
                        
                        # Probability bars
                        prob_0, prob_1 = probabilities[0], probabilities[1]
                        col2_1, col2_2 = st.columns(2)
                        with col2_1:
                            st.progress(prob_0, text=f"0: {prob_0:.2%}")
                        with col2_2:
                            st.progress(prob_1, text=f"8: {prob_1:.2%}")
                        
                        # Confidence warning
                        if not is_high_confidence:
                            st.warning("⚠️ Low confidence. Try drawing more clearly!")
                        else:
                            st.success("✅ High confidence prediction!")
                        
                        st.markdown('</div>', unsafe_allow_html=True)
            elif predict_btn:
                st.warning("⚠️ Please draw a digit first!")
            else:
                st.info("👆 Draw a digit (0 or 8) and click 'Predict Digit'")
        else:
            st.info("👆 Draw a digit (0 or 8) and click 'Predict Digit'")
    
    # Instructions
    st.markdown("---")
    st.markdown("### 💡 Drawing Tips")
    
    col3_1, col3_2 = st.columns(2)
    with col3_1:
        st.markdown("""
        **For Zeros (0):**
        - Draw complete circles/ovals
        - Keep it closed without gaps
        - Center it on the canvas
        
        **For Eights (8):**
        - Draw two connected circles
        - Top circle smaller than bottom
        - Clear connection point
        """)
    
    with col3_2:
        st.markdown("""
        **General Tips:**
        - Use stroke width 15px for best results
        - Draw clearly without hesitation
        - Fill the canvas appropriately
        - Avoid extra strokes
        """)

if __name__ == "__main__":
    main()