import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from Bio.SeqRecord import SeqRecord
from transformers import AutoTokenizer
import logging

logger = logging.getLogger(__name__)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}

def temporal_split(records: List[SeqRecord], train_max=2020, val_min=2021, val_max=2022, test_min=2023) -> Tuple[List[SeqRecord], List[SeqRecord], List[SeqRecord]]:
    """
    Splits sequence records based on collection year to avoid data leakage.
    Assumes records have `id` ending with `_YYYY`.
    """
    logger.info("Performing temporal split...")
    train_recs, val_recs, test_recs = [], [], []
    for rec in records:
        try:
            year = int(rec.id.split('_')[-1])
        except ValueError:
            logger.warning(f"Could not parse year from {rec.id}. Skipping temporal split for this record.")
            continue
            
        if year <= train_max:
            train_recs.append(rec)
        elif val_min <= year <= val_max:
            val_recs.append(rec)
        elif year >= test_min:
            test_recs.append(rec)
            
    logger.info(f"Split sizes -> Train: {len(train_recs)} | Val: {len(val_recs)} | Test: {len(test_recs)}")
    return train_recs, val_recs, test_recs


class HAMutationDataset(Dataset):
    def __init__(
        self, 
        aligned_records: List[SeqRecord], 
        variable_mask, 
        tokenizer_name="facebook/esm2_t6_8M_UR50D"
    ):
        """
        Builds the dataset by locating variable positions, mapping to raw unaligned indices,
        and dynamically creating (Masked Sequence, Target AA) samples.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.samples = []
        
        # Build mapping and samples per sequence
        for rec in aligned_records:
            aligned_seq = str(rec.seq).upper()
            
            # Map aln_idx to raw_idx natively
            raw_seq = aligned_seq.replace('-', '')
            
            raw_idx = 0
            aln2raw = {}
            for aln_idx, char in enumerate(aligned_seq):
                if char != '-':
                    aln2raw[aln_idx] = raw_idx
                    raw_idx += 1
            
            # Create isolated samples for each variable position observed in this sequence
            for aln_idx, is_variable in enumerate(variable_mask):
                if is_variable and aln_idx in aln2raw:
                    target_aa = aligned_seq[aln_idx]
                    
                    if target_aa not in AA_TO_IDX:
                        continue # Skip unsupported or ambiguous characters safely
                        
                    r_idx = aln2raw[aln_idx]
                    
                    target_label = AA_TO_IDX[target_aa]
                    self.samples.append((raw_seq, r_idx, target_label, aln_idx))
                    
        logger.info(f"Constructed PyTorch continuous masking dataset with {len(self.samples)} mutation samples.")
                    
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        seq_str, raw_idx, target_label, aln_idx = self.samples[idx]
        
        # Tokenize unaligned sequence
        inputs = self.tokenizer(
            seq_str, 
            return_tensors="pt", 
            add_special_tokens=True,
            padding="max_length",
            max_length=610,
            truncation=True
        )
        input_ids = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        
        # ESM Tokenizer adds a <cls> token at position 0. 
        # So raw unaligned index `X` strictly maps to `X + 1` in the input_ids tensor.
        token_idx = raw_idx + 1
        
        # Apply the <mask> token safely simulating the unseen variable residue
        input_ids[token_idx] = self.tokenizer.mask_token_id
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_idx": torch.tensor(token_idx, dtype=torch.long),
            "targets": torch.tensor(target_label, dtype=torch.long),
            "aln_idx": torch.tensor(aln_idx, dtype=torch.long),
            "raw_idx": torch.tensor(raw_idx, dtype=torch.long)
        }
