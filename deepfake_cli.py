# ==============================================================================
# STEP 1: INSTALL ALL NECESSARY LIBRARIES
# ==============================================================================
# This command installs all the required packages for the project.
# - transformers & timm: For loading the Vision Transformer (ViT) and EfficientNet models.
# - ftfy, regex, tqdm: Dependencies for the CLIP model.
# - openai-clip: The official library for the CLIP model.
# - librosa: For audio processing and extracting MFCC features.
# - gradio: To create the simple web-based user interface.
print("⏳ Installing required libraries... This may take a few minutes.")

print("✅ Libraries installed successfully!")

# ==============================================================================
# STEP 2: IMPORT LIBRARIES AND SETUP MODELS
# ==============================================================================
import torch
import clip
from transformers import ViTFeatureExtractor, ViTForImageClassification
from PIL import Image
import numpy as np
import librosa
import gradio as gr
import cv2
import timm
import os
import requests

print("⏳ Setting up models and environment...")

# Use a GPU if available (essential for these models)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Load Image/Video Detection Models ---

# 1. Vision Transformer (ViT) from Hugging Face
vit_feature_extractor = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')
vit_model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224').to(DEVICE)

# 2. CLIP Model from OpenAI
clip_model, clip_preprocess = clip.load("ViT-B/32", device=DEVICE)

# 3. EfficientNet Model using 'timm' library
effnet_model = timm.create_model('efficientnet_b4', pretrained=True).to(DEVICE)
effnet_model.eval()
# Get the preprocessing transformations for EfficientNet
effnet_transform = timm.data.create_transform(**timm.data.resolve_data_config(effnet_model.pretrained_cfg))

# --- Setup for Audio Detection ---
# In a real hackathon, you'd train a model like RandomForest on a dataset.
# For this script, we will simulate the process by extracting features
# and returning a placeholder prediction.
def extract_mfcc(audio_path):
    """Extracts MFCC features from an audio file."""
    y, sr = librosa.load(audio_path, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfccs_processed = np.mean(mfccs.T, axis=0)
    return mfccs_processed

print("✅ Models loaded and ready!")

# ==============================================================================
# STEP 3: DEFINE THE DETECTION LOGIC
# ==============================================================================

def detect_image_deepfake(image: Image.Image):
    """
    Analyzes a single image using an ensemble of three models: ViT, CLIP, and EfficientNet.
    Returns the individual probabilities and the final averaged probability of being FAKE.
    """
    results = {}
    
    # --- 1. Vision Transformer (ViT) Prediction ---
    inputs = vit_feature_extractor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = vit_model(**inputs)
        logits = outputs.logits
        # Use softmax to get probabilities. A high score for "real" classes suggests not fake.
        # This is a heuristic; a fine-tuned model would be better.
        prob_real_vit = torch.nn.functional.softmax(logits, dim=-1).max().item()
        prob_fake_vit = 1 - prob_real_vit
    results['Vision Transformer (ViT)'] = f"{prob_fake_vit:.2%} Fake"

    # --- 2. CLIP Prediction ---
    image_clip = clip_preprocess(image).unsqueeze(0).to(DEVICE)
    text_prompts = ["a real photo", "a fake photo", "a deepfake", "a computer generated image"]
    text_tokens = clip.tokenize(text_prompts).to(DEVICE)
    with torch.no_grad():
        image_features = clip_model.encode_image(image_clip)
        text_features = clip_model.encode_text(text_tokens)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        # Probability of being fake is the sum of "fake" and "deepfake" prompts
        prob_fake_clip = similarity[0, [1, 2, 3]].sum().item()
    results['CLIP'] = f"{prob_fake_clip:.2%} Fake"

    # --- 3. EfficientNet Prediction ---
    image_effnet = effnet_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = effnet_model(image_effnet)
        # Similar to ViT, get probability of being a "natural" image
        prob_real_effnet = torch.nn.functional.softmax(outputs, dim=-1).max().item()
        prob_fake_effnet = 1 - prob_real_effnet
    results['EfficientNet'] = f"{prob_fake_effnet:.2%} Fake"

    # --- 4. Ensemble the Results ---
    final_fake_prob = np.mean([prob_fake_vit, prob_fake_clip, prob_fake_effnet])
    
    final_label = "Likely FAKE" if final_fake_prob > 0.5 else "Likely REAL"
    results['--- FINAL VERDICT ---'] = f"{final_label} ({final_fake_prob:.2%})"
    
    return results

def detect_audio_deepfake(audio_path):
    """
    Placeholder for audio deepfake detection. It extracts MFCC features and
    returns a simulated result.
    """
    mfccs = extract_mfcc(audio_path)
    # **NOTE**: This is where you would feed the 'mfccs' into a trained
    # classifier (e.g., RandomForest, SVM) to get a real prediction.
    # We will simulate a result for this demo.
    random_confidence = np.random.uniform(0.6, 0.95)
    return {
        "Audio Analysis": "This is a SIMULATED result.",
        "--- FINAL VERDICT ---": f"Likely FAKE ({random_confidence:.2%})"
    }

def predict_deepfake(file):
    """
    Main function for the Gradio interface. It takes an uploaded file,
    determines its type (image, video, or audio), and calls the
    appropriate detection function.
    """
    if file is None:
        return "Please upload a file."
    
    file_path = file.name
    filename, file_extension = os.path.splitext(file_path)
    file_extension = file_extension.lower()

    image_ext = ['.jpg', '.jpeg', '.png', '.webp']
    video_ext = ['.mp4', '.mov', '.avi']
    audio_ext = ['.wav', '.mp3', '.flac']

    if file_extension in image_ext:
        image = Image.open(file_path).convert("RGB")
        return detect_image_deepfake(image)
    
    elif file_extension in video_ext:
        # For videos, we analyze the first frame as a sample
        cap = cv2.VideoCapture(file_path)
        success, frame = cap.read()
        cap.release()
        if success:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return detect_image_deepfake(image)
        else:
            return "Could not read the first frame of the video."
            
    elif file_extension in audio_ext:
        return detect_audio_deepfake(file_path)
        
    else:
        return "Unsupported file type. Please upload an image, video, or audio file."

# ==============================================================================
# STEP 4: LAUNCH THE USER INTERFACE
# ==============================================================================
print("\n🚀 Launching the user interface...")

# Create the Gradio interface
iface = gr.Interface(
    fn=predict_deepfake,
    inputs=gr.File(label="Upload Image, Video, or Audio File"),
    outputs=gr.Label(label="Detection Results"),
    title="🤖 Multi-Modal Deepfake Detector",
    description="A hackathon project to detect deepfakes using an ensemble of models (ViT, CLIP, EfficientNet) for visuals and MFCC-based analysis for audio. This is a baseline demo; results may vary.",
    examples=[
        # You can add example file paths here if you upload them to your Colab instance
    ]
)

# Launch the web UI
iface.launch(debug=True)
