import glob
import json
import os
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

v3 = Interpreter(model_path='models/MobileNetV3Large_quantized.tflite')
v3.allocate_tensors()
v3_in = v3.get_input_details()
v3_out = v3_interpreter = v3
v3_out_idx = v3.get_output_details()[0]['index']

v2 = Interpreter(model_path='models/MobileNetV2_quantized.tflite')
v2.allocate_tensors()
v2_in = v2.get_input_details()
v2_out_idx = v2.get_output_details()[0]['index']

nas = Interpreter(model_path='models/NASNetMobile_quantized.tflite')
nas.allocate_tensors()
nas_in = nas.get_input_details()
nas_out_idx = nas.get_output_details()[0]['index']

with open('models/pwa_plant_metadata.json') as f:
    meta = json.load(f)['metadata']

# Map plantdoc file patterns to true class index
PLANTDOC_GROUND_TRUTH = {
    'plantdoc_Apple_leaf': 3,                 # Apple healthy
    'plantdoc_Apple_rust_leaf': 2,            # Apple Cedar rust
    'plantdoc_Apple_Scab_Leaf': 0,            # Apple Scab
    'plantdoc_Bell_pepper_leaf_spot': 18,     # Bell pepper bacterial spot
    'plantdoc_Bell_pepper_leaf': 19,          # Bell pepper healthy
    'plantdoc_Blueberry_leaf': 4,             # Blueberry healthy
    'plantdoc_Cherry_leaf': 5,                # Cherry healthy
    'plantdoc_Corn_Gray_leaf_spot': 7,        # Corn Gray leaf spot
    'plantdoc_Corn_leaf_blight': 10,          # Corn Northern leaf blight
    'plantdoc_Corn_rust_leaf': 8,             # Corn Common rust
    'plantdoc_Peach_leaf': 17,                # Peach healthy
    'plantdoc_Potato_leaf_early_blight': 20,  # Potato early blight
    'plantdoc_Potato_leaf_late_blight': 22,   # Potato late blight
    'plantdoc_Raspberry_leaf': 23,            # Raspberry healthy
    'plantdoc_Soyabean_leaf': 24              # Soybean healthy
}

def get_ground_truth(filename):
    for prefix, idx in sorted(PLANTDOC_GROUND_TRUTH.items(), key=lambda x: -len(x[0])):
        if filename.startswith(prefix):
            return idx
    return None

images = sorted(glob.glob('plantdoc_*.png'))

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

results = []

for img_path in images:
    filename = os.path.basename(img_path)
    true_idx = get_ground_truth(filename)
    
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    inp = np.expand_dims(arr, axis=0)
    
    # Run V3
    v3.set_tensor(v3_in[0]['index'], inp)
    v3.invoke()
    v3_raw = v3.get_tensor(v3_out_idx)[0]
    v3_probs = v3_raw if abs(np.sum(v3_raw) - 1.0) < 0.05 else softmax(v3_raw)
    v3_top = int(np.argmax(v3_probs))
    v3_conf = float(v3_probs[v3_top] * 100)
    
    # Run V2
    v2.set_tensor(v2_in[0]['index'], inp)
    v2.invoke()
    v2_raw = v2.get_tensor(v2_out_idx)[0]
    v2_probs = v2_raw if abs(np.sum(v2_raw) - 1.0) < 0.05 else softmax(v2_raw)
    v2_top = int(np.argmax(v2_probs))
    v2_conf = float(v2_probs[v2_top] * 100)
    
    # Run NASNet
    nas.set_tensor(nas_in[0]['index'], inp)
    nas.invoke()
    nas_raw = nas.get_tensor(nas_out_idx)[0]
    nas_probs = nas_raw if abs(np.sum(nas_raw) - 1.0) < 0.05 else softmax(nas_raw)
    nas_top = int(np.argmax(nas_probs))
    nas_conf = float(nas_probs[nas_top] * 100)
    
    true_info = meta[str(true_idx)] if true_idx is not None else {}
    pred_v3_info = meta[str(v3_top)]
    pred_v2_info = meta[str(v2_top)]
    
    top3_v3 = np.argsort(v3_probs)[::-1][:3]
    diffs = []
    for rank, idx in enumerate(top3_v3[1:], start=2):
        d_info = meta[str(idx)]
        diffs.append({
            'rank': rank,
            'disease_status': d_info['disease_status'],
            'prob': f"{v3_probs[idx]*100:.2f}%"
        })
        
    v3_match = (v3_top == true_idx)
    v2_match = (v2_top == true_idx)
    nas_match = (nas_top == true_idx)
    
    results.append({
        'filename': filename,
        'true_idx': true_idx,
        'true_label': true_info.get('raw_label', 'Unknown'),
        'true_plant': true_info.get('plant_name', 'Unknown'),
        'true_botanical': true_info.get('botanical_name', 'Unknown'),
        'true_status': true_info.get('disease_status', 'Unknown'),
        'v3_prediction_idx': v3_top,
        'v3_predicted_label': pred_v3_info.get('raw_label', ''),
        'v3_predicted_plant': pred_v3_info.get('plant_name', ''),
        'v3_predicted_botanical': pred_v3_info.get('botanical_name', ''),
        'v3_predicted_status': pred_v3_info.get('disease_status', ''),
        'v3_conf': f"{v3_conf:.2f}%",
        'v3_match': v3_match,
        'v2_prediction_idx': v2_top,
        'v2_predicted_status': pred_v2_info.get('disease_status', ''),
        'v2_conf': f"{v2_conf:.2f}%",
        'v2_match': v2_match,
        'nas_prediction_idx': nas_top,
        'nas_conf': f"{nas_conf:.2f}%",
        'nas_match': nas_match,
        'symptoms': pred_v3_info.get('symptoms', ''),
        'field_recommendation': pred_v3_info.get('field_recommendation', ''),
        'differentials': diffs
    })

with open('plantdoc_test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

v3_correct = sum(1 for r in results if r['v3_match'])
v2_correct = sum(1 for r in results if r['v2_match'])
nas_correct = sum(1 for r in results if r['nas_match'])
n = len(results)

print(f"Total PlantDoc in-the-wild images tested: {n}")
print(f"MobileNetV3Large: {v3_correct}/{n} ({v3_correct/n*100:.1f}%)")
print(f"MobileNetV2: {v2_correct}/{n} ({v2_correct/n*100:.1f}%)")
print(f"NASNetMobile: {nas_correct}/{n} ({nas_correct/n*100:.1f}%)")
