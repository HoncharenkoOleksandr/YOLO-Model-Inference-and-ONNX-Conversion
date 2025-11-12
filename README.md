# YOLO Model Inference and ONNX Conversion

This project demonstrates how to:
1. Run inference using a PyTorch YOLO model
2. Convert the YOLO model to ONNX format
3. Run inference using the ONNX model

## Setup

### 1. Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Run the main script:

```bash
python yolo_inference.py
```

The script will:
1. Load the PyTorch model (`yolo11n.pt`) and run inference on `image.png`
2. Convert the model to ONNX format (`yolo11n.onnx`)
3. Run inference using the ONNX model on the same image
4. Save annotated output images to the `outputs/` directory:
   - `outputs/pytorch_detections.jpg` - Results from PyTorch model
   - `outputs/onnx_detections.jpg` - Results from ONNX model

## Output

The script prints:
- Number of detections found
- For each detection:
  - Class name
  - Confidence score
  - Bounding box coordinates [x1, y1, x2, y2]

## Files

- `yolo_inference.py` - Main inference script
- `requirements.txt` - Python dependencies
- `yolo11n.pt` - PyTorch YOLO model
- `image.png` - Test image
- `yolo11n.onnx` - ONNX model (generated after running the script)
- `outputs/` - Directory containing annotated output images

