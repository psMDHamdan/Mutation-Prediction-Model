import os
import nbformat as nbf
import re

nb = nbf.v4.new_notebook()

nb.cells.append(nbf.v4.new_markdown_cell("# Influenza HA Mutation: Colab GPU Training\nMake sure your IDE Kernel is set to your connected Colab runtime."))
nb.cells.append(nbf.v4.new_code_cell("!pip install -q torch transformers biopython scikit-learn tqdm pandas"))

nb.cells.append(nbf.v4.new_markdown_cell("## 1. Upload Data\nSince Colab executes on an isolated cloud server, it cannot see your local IDE files natively!\nRun this cell and **upload** `H1N1_aligned.fasta` from your local `data/` folder when prompted."))
nb.cells.append(nbf.v4.new_code_cell("""import os
aligned_fasta = 'H1N1_aligned.fasta'
try:
    from google.colab import files
    if not os.path.exists(aligned_fasta):
        print('Please upload H1N1_aligned.fasta')
        uploaded = files.upload()
except ImportError:
    if not os.path.exists(aligned_fasta):
        print('Not running in native Colab UI. Make sure H1N1_aligned.fasta is in your current directory.')"""))

bundled = '''import os
import torch
import logging
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict, Any
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from transformers import AutoTokenizer, EsmModel
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import matthews_corrcoef, confusion_matrix
from tqdm import tqdm
import torch.nn as nn

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
'''

for f in ['dataset.py', 'bio_utils.py', 'model.py', 'train.py', 'evaluate.py']:
    with open(f'src/{f}', 'r') as fh:
        raw = fh.read()
        raw = re.sub(r'^import.*$', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'^from .*$', '', raw, flags=re.MULTILINE)
        bundled += f'\n# --- {f} ---\n' + raw

nb.cells.append(nbf.v4.new_markdown_cell("## 2. Monolithic Source Code Array\nAll pipeline dependencies embedded together to avoid Colab `ModuleNotFoundError` since `src/` is local."))
nb.cells.append(nbf.v4.new_code_cell(bundled))

device_run = """device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Training on: {device}')
if device.type == 'cuda':
    print(torch.cuda.get_device_name(0))

if not os.path.exists(aligned_fasta):
    raise FileNotFoundError('H1N1_aligned.fasta is missing! Please execute Cell 2 and upload it.')
    
clean_records = list(SeqIO.parse(aligned_fasta, 'fasta'))
alignment_strings = [str(r.seq).upper() for r in clean_records]

entropies, variable_mask = calculate_entropy_and_variable_regions(alignment_strings)
num_vars = variable_mask.sum()
print(f'Identified {num_vars} highly variable positions based on top 25% Shannon Entropy.')

train_recs, val_recs, test_recs = temporal_split(clean_records)
print(f'Splits: Train({len(train_recs)}) | Val({len(val_recs)}) | Test({len(test_recs)})')
print('Constructing PyTorch Masking Datasets...')

train_ds = HAMutationDataset(train_recs, variable_mask)
val_ds = HAMutationDataset(val_recs, variable_mask)
test_ds = HAMutationDataset(test_recs, variable_mask)

model = HAMutationModel()

best_model_path = run_training(
    model, train_ds, val_ds, 
    output_dir='checkpoints',
    epochs=6, 
    batch_size=16, 
    lr=5e-5, 
    weight_decay=0.01,
    device=device
)

model.load_state_dict(torch.load(best_model_path, map_location=device))
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

eval_metrics = evaluate_model(model, test_loader, device=device)

baselines = Baselines(train_ds)
baseline_metrics = baselines.evaluate_baselines(test_ds)

print('\\n================ Pipeline Metric Output ================')
print(f"ESM-2 Model Top-1 Accuracy: {eval_metrics.get('acc_top1', 0):.4f} | Baseline Top-1: {baseline_metrics.get('baseline_freq_top1', 0):.4f}")
print(f"ESM-2 Model Top-3 Accuracy: {eval_metrics.get('acc_top3', 0):.4f} | Baseline Top-3: {baseline_metrics.get('baseline_pssm_top3', 0):.4f}")
print(f"ESM-2 MCC Framework Rating: {eval_metrics.get('mcc', 0):.4f}")
"""
nb.cells.append(nbf.v4.new_markdown_cell("## 3. Data Processing & Pytorch Execution\nExecutes the MSA mappings, continuous masking and Model evaluations on the GPU natively."))
nb.cells.append(nbf.v4.new_code_cell(device_run))

with open('Colab_Training_GPU.ipynb', 'w') as f:
    nbf.write(nb, f)
