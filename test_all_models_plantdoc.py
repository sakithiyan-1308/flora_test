import glob
import json
import os
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

with open('models/pwa_plant_metadata.json') as f:
    meta = json.load(f)['metadata']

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

models_to_test = [
    ('MobileNetV2_field', 'models/MobileNetV2_field_quantized.tflite'),
    ('MobileNetV2_orig', 'models/MobileNetV2_quantized.tflite'),
    ('MobileNetV3Large', 'models/MobileNetV3Large_quantized.tflite'),
    ('NASNetMobile', 'models/NASNetMobile_quantized.tflite')
]

loaded_models = {}
for name, path in models_to_test:
    if os.path.exists(path):
        interp = Interpreter(model_path=path)
        interp.allocate_tensors()
        loaded_models[name] = {
            'interp': interp,
            'in_idx': interp.get_input_details()[0]['index'],
            'out_idx': interp.get_output_details()[0]['index']
        }
        print(f"Loaded {name} ({os.path.getsize(path)/(1024*1024):.2f} MB)")
    else:
        print(f"Skipping {name}: file {path} not found yet.")

images = sorted(glob.glob('plantdoc_*.png'))
print(f"Testing on {len(images)} PlantDoc field test images...\n")

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

stats = {name: {'exact': 0, 'genus': 0, 'total': len(images)} for name in loaded_models}
detail_rows = []

for img_path in images:
    filename = os.path.basename(img_path)
    true_idx = get_ground_truth(filename)
    true_info = meta.get(str(true_idx), {}) if true_idx is not None else {}
    
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    inp = np.expand_dims(arr, axis=0)
    
    row = {'file': filename, 'true_plant': true_info.get('plant_name', '?'), 'true_disease': true_info.get('disease_status', '?'), 'preds': {}}
    
    for name, m in loaded_models.items():
        interp = m['interp']
        interp.set_tensor(m['in_idx'], inp)
        interp.invoke()
        raw = interp.get_tensor(m['out_idx'])[0]
        probs = raw if abs(np.sum(raw) - 1.0) < 0.05 else softmax(raw)
        top_idx = int(np.argmax(probs))
        conf = float(probs[top_idx] * 100)
        pred_info = meta.get(str(top_idx), {})
        
        is_exact = (top_idx == true_idx)
        is_genus = (pred_info.get('plant_name') == true_info.get('plant_name'))
        
        if is_exact:
            stats[name]['exact'] += 1
        if is_genus:
            stats[name]['genus'] += 1
            
        row['preds'][name] = {
            'plant': pred_info.get('plant_name', '?'),
            'disease': pred_info.get('disease_status', '?'),
            'conf': conf,
            'exact': is_exact,
            'genus': is_genus
        }
    detail_rows.append(row)

print("="*80)
print(f"{'Image Filename':<32} | {'True Label':<22} | " + " | ".join([f"{name[:12]:<12}" for name in loaded_models]))
print("="*80)
for r in detail_rows:
    true_lbl = f"{r['true_plant']} - {r['true_disease']}"[:22]
    preds_str = " | ".join([
        f"{'âœ“' if r['preds'][m]['exact'] else ('~' if r['preds'][m]['genus'] else 'âœ—')} {r['preds'][m]['plant'][:6]} {r['preds'][m]['conf']:.0f}%"
        for m in loaded_models
    ])
    print(f"{r['file'][:32]:<32} | {true_lbl:<22} | {preds_str}")

print("="*80)
print("\nFINAL ACCURACY SUMMARY ON PLANTDOC IN-THE-WILD IMAGES:")
print("="*80)
for name, s in stats.items():
    exact_pct = (s['exact'] / s['total']) * 100
    genus_pct = (s['genus'] / s['total']) * 100
    print(f"â€¢ {name:<20}: Exact Match = {s['exact']:>2}/{s['total']} ({exact_pct:5.1f}%) | Genus Match = {s['genus']:>2}/{s['total']} ({genus_pct:5.1f}%)")
print("="*80)
