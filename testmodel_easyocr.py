import cv2
import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
import easyocr
from PIL import Image
from datetime import datetime
import os
import numpy as np
import re

# Disable model check warning
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

print("="*60)
print("Testing Your Custom RT-DETR Model with EasyOCR")
print("="*60)

# Check for model path
model_path = "./models/rtdetr_indian_plates/final"
if not os.path.exists(model_path):
    print(f"❌ Error: Model not found at {model_path}")
    exit()

# Load YOUR trained RT-DETR model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"✓ Device: {device}")

print(f"Loading model from: {model_path}")
try:
    model = RTDetrForObjectDetection.from_pretrained(model_path)
    processor = RTDetrImageProcessor.from_pretrained(model_path)
    model = model.to(device)
    print("✓ Custom RT-DETR model loaded!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

print("Loading EasyOCR...")
# Initialize EasyOCR reader (English is usually enough for Indian plates logic)
# You can add 'hi' for Hindi if needed, but 'en' covers alphanumeric plates best
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
print("✓ EasyOCR loaded!")
print("="*60 + "\n")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

print("📹 Camera ready!")
print("\nControls:")
print("  'S' - Detect license plate")
print("  'Q' - Quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Display instructions
    display_frame = frame.copy()
    cv2.putText(display_frame, "EasyOCR Mode - Press 'S'", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('ANPR System', display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s') or key == ord('S'):
        print("\n" + "="*60)
        print("📸 Detecting...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # RT-DETR Detection
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        h, w = frame.shape[:2]
        results = processor.post_process_object_detection(
            outputs, target_sizes=[(h, w)], threshold=0.3
        )[0]
        
        valid_detections = []
        for box, score in zip(results['boxes'], results['scores']):
            if score > 0.3:
                valid_detections.append((box, score))
        
        if len(valid_detections) > 0:
            print(f"✓ Detected {len(valid_detections)} potential plate(s)\n")
            
            result_frame = frame.copy()
            
            for idx, (box, score) in enumerate(valid_detections, 1):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                confidence = float(score.cpu().numpy())
                
                # Boundary checks
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                plate_img = frame[y1:y2, x1:x2]
                if plate_img.size == 0: continue
                
                # --- PREPROCESSING FOR EASYOCR ---
                # 1. Upscale (EasyOCR loves bigger images)
                scale = 3.0
                enhanced_img = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                
                # 2. Convert to Grayscale
                gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
                
                # 3. Increase Contrast (CLAHE)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                enhanced_img = clahe.apply(gray)
                
                # 4. Optional: Simple binary threshold if needed (try without first)
                # _, enhanced_img = cv2.threshold(enhanced_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                cv2.imshow(f"Debug Crop {idx}", enhanced_img)
                # ---------------------------------
                
                # Run EasyOCR
                try:
                    # allowlist creates a constraint to only look for specific chars
                    ocr_results = reader.readtext(enhanced_img)
                     # Store results with their coordinates
                    # Format: (bbox, text, prob)
                    # bbox is [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
                    
                    valid_segments = []
                    for (bbox, text, prob) in ocr_results:
                        if prob > 0.3:
                            # Get x-coordinate of the start of the text
                            x_start = bbox[0][0] 
                            valid_segments.append((x_start, text, prob))
                            # Print raw text (your terminal might need font support to show Tamil/Hindi)
                            try:
                                print(f"      -> OCR Raw: '{text}' (conf: {prob:.2f})")
                            except:
                                print(f"      -> OCR Raw: [Complex Char] (conf: {prob:.2f})")
                    
                    # SORT BY X-COORDINATE (Left to Right)
                    # This ensures MH (left) -> 01 -> PA -> 9981 order
                    valid_segments.sort(key=lambda x: x[0])

                    full_text = ""
                    # Join sorted text                    
                    for (_, text, _) in valid_segments:
                        full_text += text
                    
                    # Clean up text (remove spaces, special chars)
                    full_text = re.sub(r'[^A-Z0-9]', '', full_text.upper())
                    
                    print(f"  Plate #{idx}:")
                    print(f"    ✓ Detection Conf: {confidence:.2%}")
                    print(f"    📋 READ TEXT: {full_text if full_text else '[No text found]'}")
                    
                    # Draw
                    cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    if full_text:
                        cv2.putText(result_frame, full_text, (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                        
                except Exception as e:
                    print(f"    ⚠ OCR error: {e}")
            
            cv2.imshow('Detection Result', result_frame)
            cv2.waitKey(0)
            cv2.destroyWindow('Detection Result')
        else:
            print("❌ No plates detected")
            
    elif key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()
