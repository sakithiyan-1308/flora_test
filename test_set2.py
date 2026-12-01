import glob
import json
import os
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

v3 = Interpreter(model_path='models/MobileNetV3Large_quantized.tflite')
v3.allocate_tensors()
v3_in = v3.get_input_details()
v3_out = v3.get_output_details()

v2 = Interpreter(model_path='models/MobileNetV2_quantized.tflite')
v2.allocate_tensors()
v2_in = v2.get_input_details()
v2_out = v2.get_output_details()

nas = Interpreter(model_path='models/NASNetMobile_quantized.tflite')
nas.allocate_tensors()
nas_in = nas.get_input_details()
nas_out = nas.get_output_details()

with open('models/pwa_plant_metadata.json') as f:
    meta = json.load(f)['metadata']

images = sorted(glob.glob('set2_*.png'))

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

results = []

for img_path in images:
    filename = os.path.basename(img_path)
    true_idx = int(filename.split('_')[1])
    
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    inp = np.expand_dims(arr, axis=0)
    
    # Run V3
    v3.set_tensor(v3_in[0]['index'], inp)
    v3.invoke()
    v3_raw = v3.get_tensor(v3_out[0]['index'])[0]
    v3_probs = v3_raw if abs(np.sum(v3_raw) - 1.0) < 0.05 else softmax(v3_raw)
    v3_top = int(np.argmax(v3_probs))
    v3_conf = float(v3_probs[v3_top] * 100)
    
    # Run V2
    v2.set_tensor(v2_in[0]['index'], inp)
    v2.invoke()
    v2_raw = v2.get_tensor(v2_out[0]['index'])[0]
    v2_probs = v2_raw if abs(np.sum(v2_raw) - 1.0) < 0.05 else softmax(v2_raw)
    v2_top = int(np.argmax(v2_probs))
    v2_conf = float(v2_probs[v2_top] * 100)
    
    # Run NASNet
    nas.set_tensor(nas_in[0]['index'], inp)
    nas.invoke()
    nas_raw = nas.get_tensor(nas_out[0]['index'])[0]
    nas_probs = nas_raw if abs(np.sum(nas_raw) - 1.0) < 0.05 else softmax(nas_raw)
    nas_top = int(np.argmax(nas_probs))
    nas_conf = float(nas_probs[nas_top] * 100)
    
    true_info = meta[str(true_idx)]
    pred_info_v3 = meta[str(v3_top)]
    pred_info_v2 = meta[str(v2_top)]
    
    top3_v3 = np.argsort(v3_probs)[::-1][:3]
    differentials = []
    for rank, idx in enumerate(top3_v3[1:], start=2):
        d_info = meta[str(idx)]
        differentials.append({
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
        'ground_truth_label': true_info['raw_label'],
        'true_plant_name': true_info['plant_name'],
        'true_botanical_name': true_info['botanical_name'],
        'agricultural_metric': true_info['agricultural_metric'],
        'true_disease_status': true_info['disease_status'],
        'is_healthy': true_info['is_healthy'],
        'v3_prediction_idx': v3_top,
        'v3_predicted_status': pred_info_v3['disease_status'],
        'v3_conf': f"{v3_conf:.2f}%",
        'v3_match': v3_match,
        'v2_prediction_idx': v2_top,
        'v2_predicted_status': pred_info_v2['disease_status'],
        'v2_conf': f"{v2_conf:.2f}%",
        'v2_match': v2_match,
        'nas_prediction_idx': nas_top,
        'nas_conf': f"{nas_conf:.2f}%",
        'nas_match': nas_match,
        'symptoms': true_info['symptoms'],
        'field_recommendation': true_info['field_recommendation'],
        'differentials': differentials
    })

with open('set2_test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

v3_matches = sum(1 for r in results if r['v3_match'])
v2_matches = sum(1 for r in results if r['v2_match'])
nas_matches = sum(1 for r in results if r['nas_match'])
n = len(results)

print(f"Total newly added images tested: {n}")
print(f"MobileNetV3Large Accuracy: {v3_matches}/{n} ({v3_matches/n*100:.1f}%)")
print(f"MobileNetV2 Accuracy: {v2_matches}/{n} ({v2_matches/n*100:.1f}%)")
print(f"NASNetMobile Accuracy: {nas_matches}/{n} ({nas_matches/n*100:.1f}%)")
