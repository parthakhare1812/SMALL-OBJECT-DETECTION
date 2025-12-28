import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# 1. Load your micro-pest model (trained on macro-imagery)
detection_model = AutoDetectionModel.from_pretrained(
    model_type='yolov5',
    model_path='models/micro_pest_v2.pt',
    confidence_threshold=0.4,
    device="cuda:0"
)

def scout_leaf(image_path):
    # 2. Sliced Prediction: Crops the macro image into smaller tiles, 
    # runs YOLO on each, and merges the results.
    result = get_sliced_prediction(
        image_path,
        detection_model,
        slice_height=256,
        slice_width=256,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2
    )
    
    # 3. Process Detections (e.g., Larvae, Aphids, Mites)
    for detection in result.to_coco_predictions():
        print(f"Detected {detection.category_name} at {detection.bbox}")

    return result