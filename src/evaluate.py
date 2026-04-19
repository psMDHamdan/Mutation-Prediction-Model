import numpy as np
import torch
import logging
from typing import Dict, Any
from sklearn.metrics import matthews_corrcoef, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

IDX_TO_AA = {i: aa for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}

class Baselines:
    def __init__(self, train_dataset):
        self.pos_counts = {}
        for sample in train_dataset.samples:
            # We must handle 3-tuple OR 4-tuple based on recent dataset upgrades
            raw_idx, target_label = sample[1], sample[2]
            if raw_idx not in self.pos_counts:
                self.pos_counts[raw_idx] = np.zeros(20)
            self.pos_counts[raw_idx][target_label] += 1
            
        self.pssm = {}
        self.freq_preds = {}
        for pos, counts in self.pos_counts.items():
            self.freq_preds[pos] = counts.argmax()
            pseudo = counts + 1.0  # Laplace smoothing
            self.pssm[pos] = pseudo / pseudo.sum()
            
    def evaluate_baselines(self, test_dataset) -> Dict[str, Any]:
        correct_freq_top1, correct_freq_top5 = 0, 0
        correct_pssm_top1, correct_pssm_top5 = 0, 0
        total = len(test_dataset.samples)
        
        for sample in test_dataset.samples:
            raw_idx, target_label = sample[1], sample[2]
            
            # Freq Baseline 
            counts = self.pos_counts.get(raw_idx, np.ones(20)/20.0)
            freq_top5 = np.argsort(counts)[::-1][:5]
            if target_label == freq_top5[0]:
                correct_freq_top1 += 1
            if target_label in freq_top5:
                correct_freq_top5 += 1
                
            # PSSM Baseline
            probs = self.pssm.get(raw_idx, np.ones(20)/20.0)
            pssm_top5 = np.argsort(probs)[::-1][:5]
            if target_label == pssm_top5[0]:
                correct_pssm_top1 += 1
            if target_label in pssm_top5:
                correct_pssm_top5 += 1
                
        metrics = {
            "baseline_freq_top1": correct_freq_top1 / total if total else 0.0,
            "baseline_freq_top5": correct_freq_top5 / total if total else 0.0,
            "baseline_pssm_top1": correct_pssm_top1 / total if total else 0.0,
            "baseline_pssm_top5": correct_pssm_top5 / total if total else 0.0
        }
        return metrics

def any_in_top_k(sorted_preds, targets, k):
    correct = 0
    for i in range(len(targets)):
        if targets[i] in sorted_preds[i, :k]:
            correct += 1
    return correct / len(targets) if len(targets) > 0 else 0.0

def expected_calibration_error(y_true, y_prob, n_bins=10):
    confidence = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)
    
    ece = 0.0
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (confidence >= bin_lower) & (confidence < bin_upper)
        if i == n_bins - 1:
            in_bin = in_bin | (confidence == 1.0)
            
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidence[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece

def evaluate_model(model, dataloader, baselines, entropies_arr, device, num_classes=20) -> Dict[str, Any]:
    model.eval()
    all_targets, all_preds_top1, all_probs = [], [], []
    all_aln_idx, all_raw_idx = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            mask_idx = batch["mask_idx"].to(device)
            targets = batch["targets"].to(device)
            
            logits = model(input_ids, attention_mask, mask_idx=mask_idx)
            probs = torch.softmax(logits, dim=-1)
            
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_preds_top1.append(probs.argmax(dim=-1).cpu().numpy())
            
            if "aln_idx" in batch:
                all_aln_idx.append(batch["aln_idx"].cpu().numpy())
            if "raw_idx" in batch:
                all_raw_idx.append(batch["raw_idx"].cpu().numpy())
            
    if not all_probs:
        return {}
        
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_preds_top1 = np.concatenate(all_preds_top1, axis=0)
    if all_aln_idx:
        all_aln_idx = np.concatenate(all_aln_idx, axis=0)
        all_raw_idx = np.concatenate(all_raw_idx, axis=0)
    
    # 1. Top-1, 3, 5
    acc_top1 = (all_preds_top1 == all_targets).mean()
    sorted_preds = np.argsort(all_probs, axis=-1)[..., ::-1]
    acc_top3 = any_in_top_k(sorted_preds, all_targets, k=3)
    acc_top5 = any_in_top_k(sorted_preds, all_targets, k=5)
    
    # 3. Calibration
    ece = expected_calibration_error(all_targets, all_probs)
    
    # 4. MCC & CM
    mcc = matthews_corrcoef(all_targets, all_preds_top1)
    cm = confusion_matrix(all_targets, all_preds_top1, labels=list(range(num_classes)))
    
    # 5. True vs Random Expected LLR & Per-Position Accuracy Mapping
    true_llrs, random_llrs = [], []
    pos_stats = {}
    
    for i in range(len(all_targets)):
        t_label = all_targets[i]
        probs = all_probs[i]
        
        # Per Pos Map
        if len(all_aln_idx) > 0:
            a_idx = all_aln_idx[i]
            r_idx = all_raw_idx[i]
            if a_idx not in pos_stats:
                pos_stats[a_idx] = {"correct": 0, "total": 0, "entropy": entropies_arr[a_idx], "raw": r_idx}
            pos_stats[a_idx]["total"] += 1
            if all_preds_top1[i] == t_label:
                pos_stats[a_idx]["correct"] += 1
                
            # LLR calculations where Baseline handles WT
            wt_label = baselines.freq_preds.get(r_idx, t_label) # Use Train Frequency as proxy for Ancestral WT
            if t_label != wt_label:
                log_p_mut = np.log(probs[t_label] + 1e-9)
                log_p_wt = np.log(probs[wt_label] + 1e-9)
                true_llrs.append(log_p_mut - log_p_wt)
                
                # Random Mutation LLR
                choices = [c for c in range(20) if c not in [t_label, wt_label]]
                r_label = np.random.choice(choices)
                log_p_rand = np.log(probs[r_label] + 1e-9)
                random_llrs.append(log_p_rand - log_p_wt)
    
    mean_true_llr = float(np.mean(true_llrs)) if true_llrs else 0.0
    mean_random_llr = float(np.mean(random_llrs)) if random_llrs else 0.0
    
    # Generate Per-Position DataFrame
    pos_df = None
    if pos_stats:
        rows = []
        for a_idx, data in pos_stats.items():
            acc = data["correct"] / data["total"]
            rows.append({"aligned_position": a_idx, "raw_sample_position": data["raw"], "entropy": data["entropy"], "accuracy": acc})
        pos_df = pd.DataFrame(rows).sort_values(by="entropy", ascending=False)
    
    example_preds = []
    num_samples = len(all_targets)
    if num_samples > 0:
        ex_indices = np.random.choice(num_samples, min(3, num_samples), replace=False)
        for idx in ex_indices:
            t_label = all_targets[idx]
            r_idx = all_raw_idx[idx] if len(all_raw_idx) > 0 else "Unknown"
            p_probs = all_probs[idx]
            top3_idx = np.argsort(p_probs)[::-1][:3]
            
            pred_strs = []
            for k_idx in top3_idx:
                pred_strs.append(f"{IDX_TO_AA[k_idx]} ({p_probs[k_idx]:.2f})")
                
            example_preds.append({
                "pos": r_idx,
                "true": IDX_TO_AA[t_label],
                "preds": ", ".join(pred_strs)
            })

    return {
        "acc_top1": acc_top1,
        "acc_top3": acc_top3,
        "acc_top5": acc_top5,
        "mcc": mcc,
        "cm": cm,
        "ece": ece,
        "mean_true_llr": mean_true_llr,
        "mean_random_llr": mean_random_llr,
        "pos_df": pos_df,
        "example_preds": example_preds
    }

def visualize_cm(cm, save_path="confusion_matrix.png"):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", 
                xticklabels=[IDX_TO_AA[i] for i in range(20)], 
                yticklabels=[IDX_TO_AA[i] for i in range(20)])
    plt.xlabel("Predicted AA")
    plt.ylabel("True Mutant AA")
    plt.title("20x20 Confusion Matrix")
    plt.savefig(save_path)
    plt.close()
