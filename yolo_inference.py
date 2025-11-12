"""
YOLO Model Inference Script
This script:
1. Loads and runs inference with PyTorch YOLO model
2. Converts the model to ONNX format
3. Runs inference with ONNX model
4. Outputs results and labeled images
"""

import torch
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import shutil


def run_pytorch_inference(model_path, image_path, output_dir="outputs"):
    """Run inference using PyTorch YOLO model"""
    print(f"\n{'='*60}")
    print("Running PyTorch YOLO Inference")
    print(f"{'='*60}")
    
    # Load the YOLO model
    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    # Run inference
    print(f"Running inference on {image_path}...")
    results = model(image_path)
    
    # Process results
    result = results[0]
    
    # Print detection results
    print(f"\nDetections found: {len(result.boxes)}")
    print("\nBounding Boxes and Labels:")
    print("-" * 60)
    
    detections = []
    for i, box in enumerate(result.boxes):
        # Get box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        confidence = box.conf[0].cpu().numpy()
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        
        detections.append({
            'class': class_name,
            'confidence': float(confidence),
            'bbox': [float(x1), float(y1), float(x2), float(y2)]
        })
        
        print(f"Detection {i+1}:")
        print(f"  Class: {class_name}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Bounding Box: [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]")
        print()
    
    # Save annotated image
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    annotated_img = result.plot()
    output_path = output_dir / "pytorch_detections.jpg"
    cv2.imwrite(str(output_path), annotated_img)
    print(f"Annotated image saved to: {output_path}")
    
    return model, detections


def convert_to_onnx(model_path, output_path="yolo11n.onnx", imgsz=640):
    """Convert YOLO PyTorch model to ONNX format"""
    print(f"\n{'='*60}")
    print("Converting Model to ONNX")
    print(f"{'='*60}")
    
    # Load the YOLO model
    model = YOLO(model_path)
    
    # Export to ONNX
    print(f"Exporting model to ONNX format...")
    model.export(format="onnx", imgsz=imgsz, simplify=True)
    
    # The export saves to the same directory with .onnx extension
    # Let's check if it was created and move/rename if needed
    onnx_path = Path(model_path).with_suffix('.onnx')
    if onnx_path.exists():
        if str(onnx_path) != output_path:
            shutil.move(str(onnx_path), output_path)
        print(f"ONNX model saved to: {output_path}")
        return output_path
    else:
        raise FileNotFoundError(f"ONNX export failed. Expected file at {onnx_path}")


def run_onnx_inference(onnx_path, image_path, output_dir="outputs"):
    """Run inference using ONNX model"""
    print(f"\n{'='*60}")
    print("Running ONNX Inference")
    print(f"{'='*60}")
    
    # Use Ultralytics YOLO to load ONNX model (simpler and more reliable)
    print(f"Loading ONNX model from {onnx_path}...")
    model = YOLO(onnx_path)
    
    # Run inference
    print(f"Running inference on {image_path}...")
    results = model(image_path)
    
    # Process results
    result = results[0]
    
    # Print detection results
    print(f"\nDetections found: {len(result.boxes)}")
    print("\nBounding Boxes and Labels:")
    print("-" * 60)
    
    detections = []
    for i, box in enumerate(result.boxes):
        # Get box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        confidence = box.conf[0].cpu().numpy()
        class_id = int(box.cls[0].cpu().numpy())
        class_name = model.names[class_id]
        
        detections.append({
            'class': class_name,
            'confidence': float(confidence),
            'bbox': [float(x1), float(y1), float(x2), float(y2)]
        })
        
        print(f"Detection {i+1}:")
        print(f"  Class: {class_name}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Bounding Box: [{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]")
        print()
    
    # Save annotated image
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    annotated_img = result.plot()
    output_path = output_dir / "onnx_detections.jpg"
    cv2.imwrite(str(output_path), annotated_img)
    print(f"Annotated image saved to: {output_path}")
    
    return detections


def main():
    """Main function to run all tasks"""
    model_path = "yolo11n.pt"
    image_path = "image.png"
    onnx_path = "yolo11n.onnx"
    
    # Check if files exist
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Task 1: Run PyTorch inference
    pytorch_model, pytorch_detections = run_pytorch_inference(model_path, image_path)
    
    # Task 2: Convert to ONNX
    onnx_path = convert_to_onnx(model_path, onnx_path)
    
    # Task 3: Run ONNX inference
    onnx_detections = run_onnx_inference(onnx_path, image_path)
    
    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"PyTorch model detections: {len(pytorch_detections)}")
    print(f"ONNX model detections: {len(onnx_detections)}")
    print(f"\nAll output images saved to: outputs/")
    print(f"ONNX model saved to: {onnx_path}")


if __name__ == "__main__":
    main()

