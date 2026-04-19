import torch
import numpy as np
import logging
from transformers import AutoTokenizer
import sys
import os

sys.path.append(os.path.dirname(__file__))
from dataset import AA_TO_IDX, IDX_TO_AA
from bio_utils import map_alignment_to_raw_indices

logger = logging.getLogger(__name__)

def predict_mutations(
    model, 
    aligned_seq: str, 
    aligned_idx: int, 
    device="cuda",
    top_k=5
):
    """
    Inference interface predicting Top-K amino acids for a specific aligned position.
    It automatically unaligns the sequence, calculates the raw masking position, and scores LLRs.
    
    Args:
        model: Trained HAMutationModel
        aligned_seq: The full biological sequence with gaps (-) from MSA
        aligned_idx: The target position to evaluate on the aligned index coordinate.
        device: CPU or CUDA
        top_k: Return top predictions
        
    Returns:
        Dict detailing the context and predictions.
    """
    model.eval()
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model.esm.name_or_path, local_files_only=False)
    
    aln2raw = map_alignment_to_raw_indices(aligned_seq)
    if aligned_idx not in aln2raw:
        raise ValueError("Provided aligned index corresponds to a gap ('-') in this sequence!")
        
    raw_idx = aln2raw[aligned_idx]
    raw_seq = aligned_seq.replace('-', '')
    wt_aa = raw_seq[raw_idx].upper()
    
    if wt_aa not in AA_TO_IDX:
        raise ValueError(f"Wild-type amino acid {wt_aa} is not recognized or is ambiguous.")
    wt_label_idx = AA_TO_IDX[wt_aa]
    
    inputs = tokenizer(raw_seq, return_tensors="pt", add_special_tokens=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    
    # 0 is <cls> token, so raw character `N` is position `N+1`
    token_idx = raw_idx + 1
    input_ids[0, token_idx] = tokenizer.mask_token_id
    mask_idx_tensor = torch.tensor([token_idx], dtype=torch.long, device=device)
    
    with torch.no_grad():
        logits = model(input_ids, attention_mask, mask_idx=mask_idx_tensor)[0]
        # shape: (20,) representing biological AAs
        
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    
    # Baseline probability for Wild-Type
    wt_log_prob = log_probs[wt_label_idx]
    
    # Log-Likelihood Ratio calculation (LLR = log(P_mutant) - log(P_wt))
    llr = log_probs - wt_log_prob
    
    # Organize Top-K
    top_indices = np.argsort(probs)[::-1][:top_k]
    predictions = []
    
    for idx in top_indices:
        aa = IDX_TO_AA[idx]
        predictions.append({
            "amino_acid": aa,
            "probability": float(probs[idx]),
            "llr_score": float(llr[idx]),
            "is_wt": bool(aa == wt_aa)
        })
        
    logger.info(f"Predicted for raw index {raw_idx} (Aligned {aligned_idx}): Top-1 -> {predictions[0]['amino_acid']}")
        
    return {
        "raw_sequence": raw_seq,
        "raw_index": raw_idx,
        "aligned_index": aligned_idx,
        "wild_type": wt_aa,
        "top_predictions": predictions
    }
