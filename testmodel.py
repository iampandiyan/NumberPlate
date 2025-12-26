import cv2
import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from paddleocr import PaddleOCR
from PIL import Image
from datetime import datetime
import os
import numpy as np

# Disable model check warning
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

print("="*60)
print("Testing Your Custom RT-DETR Model (Apache 2.0)")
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

print("Loading PaddleOCR...")

# Initialize PaddleOCR with minimal args to avoid version conflicts
try:
    # use_angle_cls=True helps with rotated text
    # lang='en' detects English characters (standard for Indian plates)
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
except:
    print("⚠ Warning: init failed, trying fallback...")
    ocr = PaddleOCR(lang='en')

print("✓ PaddleOCR loaded!")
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
    
    # Display instructions on frame
    display_frame = frame.copy()
    cv2.putText(display_frame, "Your Custom Model - Press 'S'", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('RT-DETR License Plate Detector', display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('s') or key == ord('S'):
        print("\n" + "="*60)
        print("📸 Detecting with RT-DETR...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Convert to PIL for model
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Process with RT-DETR
        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Post-process
        h, w = frame.shape[:2]
        results = processor.post_process_object_detection(
            outputs,
            target_sizes=[(h, w)],
            threshold=0.4  # Increased confidence threshold slightly
        )[0]
        
        # Filter valid detections
        valid_detections = []
        for box, score, label in zip(results['boxes'], results['scores'], results['labels']):
            if score > 0.4:
                valid_detections.append((box, score))
        
        if len(valid_detections) > 0:
            print(f"✓ Detected {len(valid_detections)} potential plate(s)\n")
            
            # Save original image
            vehicle_path = f"vehicle_{timestamp}.jpg"
            cv2.imwrite(vehicle_path, frame)
            
            result_frame = frame.copy()
            
            for idx, (box, score) in enumerate(valid_detections, 1):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                confidence = float(score.cpu().numpy())
                
                # Ensure coordinates are within frame
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                # Crop plate
                plate_img = frame[y1:y2, x1:x2]
                
                if plate_img.size == 0:
                    continue
                
                # --- IMAGE ENHANCEMENT FOR OCR ---
                # 1. Upscale significantly (4x)
                scale = 4.0
                enhanced_img = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                
                # 2. Sharpening Kernel
                kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
                enhanced_img = cv2.filter2D(enhanced_img, -1, kernel)
                
                # 3. Increase Contrast using CLAHE (works better than simple thresholding)
                # Convert to LAB color space
                lab = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                # Apply CLAHE to L-channel
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                cl = clahe.apply(l)
                
                # Merge and convert back to BGR
                limg = cv2.merge((cl,a,b))
                enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                
                # Show debug window to see what OCR sees
                cv2.imshow(f"Enhanced Plate #{idx}", enhanced_img)
                # ========================================================
                # --------------------------------
                
                # OCR
                try:
                    # Run OCR on enhanced image
                    # Note: We use cls=False to avoid the error you saw earlier
                    ocr_result = ocr.predict(enhanced_img)
                    
                    full_text = ""
                    if ocr_result:
                        # Handle different PaddleOCR return formats
                        result_data = ocr_result[0] if isinstance(ocr_result, list) else ocr_result
                        
                        if result_data:
                            for item in result_data:
                                # Safe extraction
                                if len(item) >= 2:
                                    text_info = item[1] # This should be (text, score) or just text
                                    
                                    # Handle case where it returns (text, score) tuple/list
                                    if isinstance(text_info, (list, tuple)):
                                        text_segment = text_info[0]
                                        conf_segment = text_info[1] if len(text_info) > 1 else 0.0
                                    # Handle case where it returns just text string
                                    elif isinstance(text_info, str):
                                        text_segment = text_info
                                        conf_segment = 0.0
                                    else:
                                        continue
                                        
                                    print(f"      -> OCR Segment: '{text_segment}' (conf: {conf_segment:.2f})")
                                    
                                    # Filter: keep only alphanumeric
                                    clean_segment = ''.join(c for c in text_segment if c.isalnum())
                                    full_text += clean_segment
                    
                    full_text = full_text.upper()
                        
                    print(f"  Plate #{idx}:")
                    print(f"    ✓ Detection Conf: {confidence:.2%}")
                    print(f"    📋 READ TEXT: {full_text if full_text else '[No text found]'}")
                    
                    # Save plate image
                    plate_path = f"plate_{timestamp}_{idx}.jpg"
                    cv2.imwrite(plate_path, plate_img)
                    
                    # Draw on result frame
                    cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    if full_text:
                        cv2.putText(result_frame, full_text, (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                        
                except Exception as e:
                    print(f"    ⚠ OCR error: {e}")
                    import traceback
                    traceback.print_exc()
            
            cv2.imshow('Detection Result', result_frame)
            print("="*60)
            print("Press any key to continue...")
            cv2.waitKey(0)
            cv2.destroyWindow('Detection Result')
            # Close debug windows
            for i in range(1, 10):
                try: cv2.destroyWindow(f"Debug Crop #{i}")
                except: pass
        else:
            print("❌ No plates detected with confidence > 40%")
            print("="*60 + "\n")
    
    elif key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✓ Program ended")
