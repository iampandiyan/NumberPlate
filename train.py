import torch
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor, Trainer, TrainingArguments
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import random

print("="*60)
print("Training RT-DETR on Your Roboflow Dataset")
print("="*60)

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"✓ Device: {device}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print("="*60 + "\n")

class LicensePlateDataset(Dataset):
    """Dataset loader for Roboflow COCO format"""
    
    def __init__(self, coco_json_path, images_dir, processor, image_ids_subset=None):
        self.images_dir = Path(images_dir)
        self.processor = processor
        
        # Load COCO annotations
        print(f"Loading annotations from: {coco_json_path}")
        with open(coco_json_path, 'r') as f:
            self.coco_data = json.load(f)
        
        # Create mappings
        self.images = {img['id']: img for img in self.coco_data['images']}
        
        # Group annotations by image_id
        self.annotations = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append(ann)
        
        # Get valid image IDs (with annotations)
        valid_ids = [img_id for img_id in self.images.keys() 
                     if img_id in self.annotations and len(self.annotations[img_id]) > 0]
        
        # Use subset if provided (for train/val split)
        if image_ids_subset is not None:
            self.image_ids = [img_id for img_id in valid_ids if img_id in image_ids_subset]
        else:
            self.image_ids = valid_ids
        
        print(f"✓ Using {len(self.image_ids)} images")
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        
        # Load image
        img_path = self.images_dir / img_info['file_name']
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"⚠ Error loading {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
        
        # Get annotations
        anns = self.annotations[img_id]
        
        # Create COCO-style annotations list for processor
        target_annotations = []
        for ann in anns:
            target_annotations.append({
                "bbox": ann['bbox'],  # Keep original [x, y, w, h] from JSON
                "category_id": 0,     # Force class 0
                "area": ann['bbox'][2] * ann['bbox'][3],
                "iscrowd": 0,
                "image_id": img_id
            })
            
        # Create target dict for processor
        target = {
            "image_id": img_id,
            "annotations": target_annotations
        }
        
        # Process with RT-DETR processor
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        
        # Remove batch dimension
        pixel_values = encoding["pixel_values"].squeeze(0)
        
        # Get processed labels
        labels = encoding["labels"][0]  # Get first item from batch
        
        return {
            "pixel_values": pixel_values, 
            "labels": labels
        }


def collate_fn(batch):
    """Collate function for DataLoader"""
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    labels = [item["labels"] for item in batch]
    return {"pixel_values": pixel_values, "labels": labels}

def split_dataset(coco_json_path, train_ratio=0.8):
    """Split dataset into train and validation sets"""
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Get all image IDs with annotations
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)
    
    image_ids = list(annotations_by_image.keys())
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(image_ids)
    
    split_idx = int(len(image_ids) * train_ratio)
    train_ids = set(image_ids[:split_idx])
    val_ids = set(image_ids[split_idx:])
    
    print(f"\n📊 Dataset Split:")
    print(f"   Total images: {len(image_ids)}")
    print(f"   Training: {len(train_ids)} ({train_ratio*100:.0f}%)")
    print(f"   Validation: {len(val_ids)} ({(1-train_ratio)*100:.0f}%)")
    
    return train_ids, val_ids

def train():
    # Configuration
    TRAIN_ANNOTATIONS = "./roboflowimages/train/_annotations.coco.json"
    TRAIN_IMAGES = "./roboflowimages/train"
    OUTPUT_DIR = "./models/rtdetr_indian_plates"
    
    print("📁 Dataset Configuration:")
    print(f"   Images folder: {TRAIN_IMAGES}")
    print(f"   Annotations: {TRAIN_ANNOTATIONS}")
    
    # Split dataset into train and validation
    train_ids, val_ids = split_dataset(TRAIN_ANNOTATIONS, train_ratio=0.8)
    
    # Load RT-DETR model and processor
    print("\n🔄 Loading RT-DETR model (Apache 2.0 License)...")
    processor = RTDetrImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
    
    model = RTDetrForObjectDetection.from_pretrained(
        "PekingU/rtdetr_r50vd",
        num_labels=1,  # Only license plate
        ignore_mismatched_sizes=True
    )
    
    print("✓ RT-DETR model loaded!\n")
    
    # Create datasets
    print("📦 Preparing datasets...")
    train_dataset = LicensePlateDataset(
        coco_json_path=TRAIN_ANNOTATIONS,
        images_dir=TRAIN_IMAGES,
        processor=processor,
        image_ids_subset=train_ids
    )
    
    val_dataset = LicensePlateDataset(
        coco_json_path=TRAIN_ANNOTATIONS,
        images_dir=TRAIN_IMAGES,
        processor=processor,
        image_ids_subset=val_ids
    )
    
    print()
    
    # Training arguments
    print("⚙️  Training Configuration:")
    print("   Model: RT-DETR-L (Apache 2.0)")
    print("   Epochs: 100")
    print("   Batch Size: 4 (optimized for 6GB VRAM)")
    print("   Learning Rate: 1e-5")
    print("   Mixed Precision: FP16 (faster on RTX 4050)")
    print("   Estimated Time: 30-60 minutes")
    print()
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=100,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-5,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=10,
        save_steps=50,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=50,
        remove_unused_columns=False,
        fp16=True,
        dataloader_num_workers=0,  # Windows compatibility
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        report_to="none",
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
    )
    
    # Start training
    print("="*60)
    print("🚀 STARTING TRAINING...")
    print("="*60)
    print("Watch the 'loss' value - it should decrease over time")
    print("Lower loss = better model performance")
    print("Training will save checkpoints automatically\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
    
    # Save final model
    final_dir = f"{OUTPUT_DIR}/final"
    print(f"\n💾 Saving final model to: {final_dir}")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"✓ Model saved: {final_dir}")
    print(f"✓ Logs: {OUTPUT_DIR}/logs")
    print(f"✓ Checkpoints: {OUTPUT_DIR}/checkpoint-*")
    print("\n🎉 Your custom RT-DETR model is ready!")
    print("   Next: Run test_rtdetr_model.py to test it")
    print("="*60)

if __name__ == "__main__":
    train()
