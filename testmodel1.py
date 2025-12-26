import cv2
import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from paddleocr import PaddleOCR
from PIL import Image
from datetime import datetime
import os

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

# FIX: Removed 'show_log', 'use_gpu', and updated 'use_angle_cls'
try:
    # Minimal arguments - let defaults handle the rest
    # use_angle_cls=True helps with rotated text (common on plates)
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
except Exception as e:
    print(f"Warning: Could not init with use_angle_cls, trying basic init. Error: {e}")
    try:
        ocr = PaddleOCR(lang='en')
    except Exception as e2:
        print(f"❌ Critical Error initializing PaddleOCR: {e2}")
        exit()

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
            threshold=0.3  # Detection threshold
        )[0]
        
        # Count valid detections
        valid_detections = []
        for box, score, label in zip(results['boxes'], results['scores'], results['labels']):
            if score > 0.3:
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
                
                # OCR
                try:
                    ocr_result = ocr.predict(plate_img)
                    text = ""
                    if ocr_result and ocr_result[0]:
                        text = ' '.join([line[1][0] for line in ocr_result[0]])
                        
                    print(f"  Plate #{idx}:")
                    print(f"    ✓ Confidence: {confidence:.2%}")
                    print(f"    📋 Text: {text if text else '[No text read]'}")
                    
                    # Save plate image
                    plate_path = f"plate_{timestamp}_{idx}.jpg"
                    cv2.imwrite(plate_path, plate_img)
                    
                    # Draw on result frame
                    cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    if text:
                        cv2.putText(result_frame, text, (x1, y1-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        
                except Exception as e:
                    print(f"    ⚠ OCR error: {e}")
            
            cv2.imshow('Detection Result', result_frame)
            print("="*60)
            print("Press any key to continue...")
            cv2.waitKey(0)
            cv2.destroyWindow('Detection Result')
        else:
            print("❌ No plates detected with confidence > 30%")
            print("="*60 + "\n")
    
    elif key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✓ Program ended")
