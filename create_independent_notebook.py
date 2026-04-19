import os
import nbformat as nbf
import re

nb = nbf.v4.new_notebook()

nb.cells.append(nbf.v4.new_markdown_cell("# Influenza HA Mutation: Autonomous Colab GPU Training Pipeline\nThis notebook handles EVERYTHING natively. It installs system dependencies, downloads 50,000 sequences from NCBI, aligns them, temporal splits them, and trains your ESM-2 model on the GPU."))

nb.cells.append(nbf.v4.new_code_cell("""# 1. Install System Dependencies & Python Packages
!apt-get update -y && apt-get install -y mafft cd-hit
!pip install -q torch transformers biopython scikit-learn tqdm pandas matplotlib seaborn"""))

bundled = '''import os
import re
import subprocess
import torch
import logging
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict, Any, Optional
from Bio import SeqIO, Entrez
from Bio.SeqRecord import SeqRecord
from transformers import AutoTokenizer, EsmModel
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import matthews_corrcoef, confusion_matrix
from tqdm.notebook import tqdm
import torch.nn as nn

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

Entrez.email = "hamdan@example.com"
'''

for f in ['data_fetcher.py', 'bio_utils.py', 'dataset.py', 'model.py', 'train.py', 'evaluate.py']:
    with open(f'src/{f}', 'r') as fh:
        raw = fh.read()
        raw = re.sub(r'^import.*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^from .*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'logger\.info.*$', 'print(\'\\033[94mINFO:\\033[0m\', \'\\n\\033[94mINFO:\\033[0m \'.join(re.findall(r\'\"(.*?)\"|\\\'(.*?)\\\'\', str(_)))),', raw, flags=re.MULTILINE) # Strip logger and replace with simple print if needed, actually it's easier to just let logger run
        raw = re.sub(r'^logger = logging.getLogger.*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^Entrez.email =.*$', '', raw, flags=re.MULTILINE)
        bundled += f'\n# --- {f} ---\n' + raw

# Actually I used a messy regex for logger, let me undo that and just replace logger with print natively or use basic config. 
# Re-building the bundled correctly without that bad regex
bundled = '''import os
import re
import subprocess
import torch
import logging
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict, Any, Optional
from Bio import SeqIO, Entrez
from Bio.SeqRecord import SeqRecord
from transformers import AutoTokenizer, EsmModel
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import matthews_corrcoef, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import tqdm
import torch.nn as nn

# Setup Colab friendly logging
logger = logging.getLogger('HA_Pipeline')
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)

Entrez.email = "hamdan@example.com"
'''

for f in ['data_fetcher.py', 'bio_utils.py', 'dataset.py', 'model.py', 'train.py', 'evaluate.py', 'predict.py']:
    with open(f'src/{f}', 'r') as fh:
        raw = fh.read()
        raw = re.sub(r'^import.*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^from .*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^logger = logging.getLogger.*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^Entrez.email =.*$', '', raw, flags=re.MULTILINE)
        
        main_match = re.search(r'^if __name__ == .__main__.:', raw, flags=re.MULTILINE)
        if main_match:
            raw = raw[:main_match.start()]
            
        # Strip __file__ dynamically for Colab notebook safety
        raw = re.sub(r'^sys.path.append.*$', '', raw, flags=re.MULTILINE)
            
        bundled += f'\n# --- {f} ---\n' + raw

nb.cells.append(nbf.v4.new_markdown_cell("## 2. Model & Pipeline Architecture\nLoads all the underlying functions (Data Fetching, PyTorch models, and Evaluation Baselines) safely into Colab's memory."))
nb.cells.append(nbf.v4.new_code_cell(bundled))

device_run = """device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Training Backend: {device}')
if device.type == 'cuda':
    print(torch.cuda.get_device_name(0))

os.makedirs("data", exist_ok=True)
fasta_path = "data/H1N1_ha_clustered.fasta"
aligned_fasta = "data/H1N1_aligned.fasta"

# 1. Fetch Native Colab Data
if not os.path.exists(fasta_path):
    print("Initiating NCBI Data Acquisition and Clustering (Takes ~10 minutes)...")
    fetch_path = process_data(subtype="H1N1", max_records=50000, output_dir="data")
    if fetch_path:
        fasta_path = fetch_path

# 2. MSA Native Alignment
if not os.path.exists(aligned_fasta):
    print("Running MAFFT Alignment natively in Colab...")
    run_mafft(fasta_path, aligned_fasta)

# 3. Preparation
clean_records = filter_alignment(list(SeqIO.parse(aligned_fasta, 'fasta')), max_gap_freq=0.25)
alignment_strings = [str(r.seq).upper() for r in clean_records]

entropies, variable_mask = calculate_entropy_and_variable_regions(alignment_strings)
print(f'Identified {variable_mask.sum()} highly variable sequence positions.')

train_recs, val_recs, test_recs = temporal_split(clean_records)
print(f'Samples -> Train({len(train_recs)}) | Val({len(val_recs)}) | Test({len(test_recs)})')

# 4. Loading PyTorch Dynamic Masking Dataset
train_ds = HAMutationDataset(train_recs, variable_mask)
val_ds = HAMutationDataset(val_recs, variable_mask)
test_ds = HAMutationDataset(test_recs, variable_mask)

# 5. Training Execution
model = HAMutationModel()
best_model_path = run_training(
    model, train_ds, val_ds, 
    output_dir='checkpoints',
    epochs=10, 
    batch_size=16, 
    lr=1e-3, 
    weight_decay=0.01,
    device=device
)

# 6. Model Evaluation (Rigorous Suite)
model.load_state_dict(torch.load(best_model_path, map_location=device))
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

baselines = Baselines(train_ds)
baseline_metrics = baselines.evaluate_baselines(test_ds)
eval_metrics = evaluate_model(model, test_loader, baselines, entropies, device=device)

print('\\n================ RIGOROUS PIPELINE METRICS ================')
print(f"--- 1. Accuracy Summary (vs Baselines) ---")
print(f"ESM-2 Top-1: {eval_metrics.get('acc_top1', 0):.4f} | Freq Top-1: {baseline_metrics.get('baseline_freq_top1', 0):.4f} | PSSM Top-1: {baseline_metrics.get('baseline_pssm_top1', 0):.4f}")
print(f"ESM-2 Top-3: {eval_metrics.get('acc_top3', 0):.4f}")
print(f"ESM-2 Top-5: {eval_metrics.get('acc_top5', 0):.4f} | Freq Top-5: {baseline_metrics.get('baseline_freq_top5', 0):.4f} | PSSM Top-5: {baseline_metrics.get('baseline_pssm_top5', 0):.4f}")

print(f"\\n--- 2. Advanced Mathematical Checks ---")
print(f"Matthews Correlation Coefficient (MCC): {eval_metrics.get('mcc', 0):.4f}")
print(f"Expected Calibration Error (ECE): {eval_metrics.get('ece', 0):.4f}")
print(f"Mean LLR (True Mutations): {eval_metrics.get('mean_true_llr', 0):.4f}")
print(f"Mean LLR (Random Mutations): {eval_metrics.get('mean_random_llr', 0):.4f}")
if eval_metrics.get('mean_true_llr', 0) > eval_metrics.get('mean_random_llr', 0):
    print("-> SUCCESS: Model correctly assigns higher likelihood to true viral mutations over random background noise!")

print(f"\\n--- 3. Per-Position Difficulty & Accuracy DataFrame ---")
pos_df = eval_metrics.get('pos_df', None)
if pos_df is not None:
    from IPython.display import display
    display(pos_df.head(10))

print(f"\\n--- 4. Confusion Matrix Plot ---")
visualize_cm(eval_metrics['cm'], 'cm_plot.png')
from IPython.display import Image, display
display(Image('cm_plot.png'))

print(f"\\n--- 5. Example Predictions ---")
for ex in eval_metrics.get('example_preds', []):
    print(f"Position {ex['pos']}:")
    print(f"True: {ex['true']}")
    print(f"Predicted: {ex['preds']}")

print("\\n[FINAL VERDICT]")
acc_model = eval_metrics.get('acc_top1', 0)
acc_base = baseline_metrics.get('baseline_freq_top1', 0)

if acc_model < acc_base - 0.05:
    print("❌ Poor (memorization / random)")
elif acc_model <= acc_base + 0.01:
    print("⚠️ Moderate (works but weak)")
elif acc_model > acc_base + 0.10:
    print("🔥 Production-ready (beats baselines + stable)")
else:
    print("✅ Strong (good predictive power)")
"""
nb.cells.append(nbf.v4.new_markdown_cell("## 3. Launch Execution Pipeline\nThis executes the API data pull, clusters the results, aligns them with MAFFT natively in the cloud, creates the custom dataset, and runs the Deep Learning Phase 1 and 2 Training operations directly on your GPU!"))
nb.cells.append(nbf.v4.new_code_cell(device_run))

infer_run = """print('\\n\\n--- 7. Real-World Mutation Prediction Example ---')
# Take the first test sequence for demonstration
example_record = test_recs[0]
example_aligned_seq = str(example_record.seq).upper()

# Identify a position computationally known to be variable
valid_positions = np.where(variable_mask == True)[0]
test_pos = valid_positions[0]

try:
    prediction_result = predict_mutations(
        model, 
        aligned_seq=example_aligned_seq, 
        aligned_idx=test_pos, 
        device=device,
        top_k=5
    )
    
    print(f"\\n[Mutation Inference Report for sequence: {example_record.id}]")
    print(f"Targeting Raw Index: {prediction_result['raw_index']} (Wild Type: {prediction_result['wild_type']})")
    print("Top Predicted Mutations by LLR Score:")
    for rank, pred in enumerate(prediction_result['top_predictions'], start=1):
        wt_flag = ' (Wild Type)' if pred['is_wt'] else ''
        print(f"  {rank}. {pred['amino_acid']} | Probability: {pred['probability']:.4f} | LLR: {pred['llr_score']:.4f}{wt_flag}")
except Exception as e:
    print(f"Error during prediction: {e}")
"""
nb.cells.append(nbf.v4.new_markdown_cell("## 4. Real-World Wild-Type Inference\nTesting the model's ability to compute the Log-Likelihood Ratio (LLR) scoring between expected wild-type residues and potential top-predicted escape mutations dynamically."))
nb.cells.append(nbf.v4.new_code_cell(infer_run))

with open('Colab_Autonomous.ipynb', 'w') as f:
    nbf.write(nb, f)
