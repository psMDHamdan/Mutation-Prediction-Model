import os
import subprocess
import logging
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)

def run_mafft(input_fasta: str, output_fasta: str, threads: int = -1):
    """
    Runs MAFFT alignment via subprocess.
    """
    logger.info(f"Running MAFFT on {input_fasta}...")
    cmd = [
        "mafft", 
        "--auto", 
        "--thread", str(threads),
        input_fasta
    ]
    try:
        with open(output_fasta, "w") as out_f:
            subprocess.run(cmd, stdout=out_f, stderr=subprocess.DEVNULL, check=True)
        logger.info(f"MAFFT alignment saved to {output_fasta}")
    except subprocess.CalledProcessError as e:
        logger.error("MAFFT execution failed. Is it installed on the system (`apt-get install mafft`)?")
        raise e

def filter_alignment(alignment_records: List[SeqRecord], max_gap_freq: float = 0.25) -> List[SeqRecord]:
    """
    Removes sequences from alignment that have an excessive amount of gaps,
    and removes columns that have too many gaps across all sequences.
    Returns cleaned alignment records.
    """
    logger.info(f"Filtering alignment of {len(alignment_records)} sequences...")
    
    seq_strings = [str(rec.seq) for rec in alignment_records]
    seq_len = len(seq_strings[0])
    num_seqs = len(seq_strings)
    
    # 1. Column gap filtering
    valid_cols = []
    for i in range(seq_len):
        col_gaps = sum(1 for s in seq_strings if s[i] == '-')
        if (col_gaps / num_seqs) <= max_gap_freq:
            valid_cols.append(i)
            
    # Reconstruct sequences with only valid columns
    cleaned_seqs = []
    for s in seq_strings:
        cleaned_seqs.append("".join(s[i] for i in valid_cols))
        
    num_valid_cols = len(valid_cols)
    
    # 2. Sequence gap filtering
    final_records = []
    for idx, rec in enumerate(alignment_records):
        seq = cleaned_seqs[idx]
        seq_gaps = seq.count('-')
        if (seq_gaps / num_valid_cols) <= max_gap_freq:
            # We must make a new Seq object or modify it cleanly
            # For simplicity, we can just replace the sequence string directly in Biopython
            from Bio.Seq import Seq
            rec.seq = Seq(seq)
            final_records.append(rec)
            
    logger.info(f"Alignment filtered. {len(final_records)} sequences and {num_valid_cols} columns retained.")
    return final_records

def map_alignment_to_raw_indices(aligned_seq: str) -> Dict[int, int]:
    """
    Creates a mapping from the alignment index to the raw, unaligned sequence index.
    
    Args:
        aligned_seq: String containing amino acids and gaps ('-')
        
    Returns:
        Mapping dictionary where:
        key = Alignment position index (0-indexed)
        value = Unaligned sequence index (0-indexed)
                If the aligned position is a gap, it is omitted from the mapping.
    """
    mapping = {}
    raw_idx = 0
    for aln_idx, char in enumerate(aligned_seq):
        if char != '-':
            mapping[aln_idx] = raw_idx
            raw_idx += 1
    return mapping

def calculate_entropy_and_variable_regions(
    alignment_strings: List[str], 
    gap_threshold: float = 0.25, 
    min_maf: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates Shannon entropy per aligned position.
    Finds variable regions based on top 25% entropy.
    
    Args:
        alignment_strings: List of aligned sequence strings
        gap_threshold: Maximum gap fraction allowed to consider a column
        min_maf: Minimum Minor Allele Frequency required
        
    Returns:
        entropies: Array of entropy values (length = alignment sequence length)
        variable_mask: Boolean array indicating variable positions
    """
    seq_len = len(alignment_strings[0])
    entropies = np.zeros(seq_len)
    valid_mask = np.ones(seq_len, dtype=bool)
    
    num_seqs = len(alignment_strings)
    
    for i in range(seq_len):
        col = [seq[i] for seq in alignment_strings]
        counts = Counter(col)
        
        # Calculate gap freq
        gap_freq = counts.get('-', 0) / num_seqs
        if gap_freq > gap_threshold:
            valid_mask[i] = False
            continue
            
        # Extract AA counts
        aa_counts = {k: v for k, v in counts.items() if k != '-'}
        total_aa = sum(aa_counts.values())
        
        if total_aa == 0:
            valid_mask[i] = False
            continue
            
        # Shannon entropy
        ent = 0.0
        for count in aa_counts.values():
            p_i = count / total_aa
            ent -= (p_i * np.log2(p_i))
        entropies[i] = ent
        
        # Minor Allele Frequency (MAF)
        if len(aa_counts) <= 1:
            valid_mask[i] = False
            continue
            
        sorted_counts = sorted(aa_counts.values(), reverse=True)
        maf = sorted_counts[1] / total_aa
        if maf < min_maf:
            valid_mask[i] = False
            continue

    valid_entropies = entropies[valid_mask]
    if len(valid_entropies) == 0:
        return entropies, np.zeros(seq_len, dtype=bool)
        
    # Top 25% of valid entropies (75th percentile)
    threshold = np.percentile(valid_entropies, 75)
    
    variable_mask = valid_mask & (entropies >= threshold)
    
    return entropies, variable_mask

def extract_reference_mapping(alignment_records: List[SeqRecord], ref_id: str = None) -> Dict[int, int]:
    """
    Extracts the gap-to-raw mapping for a specific reference sequence in the alignment.
    If ref_id is None, takes the first sequence.
    """
    ref_seq = None
    if ref_id:
        for rec in alignment_records:
            if rec.id == ref_id:
                ref_seq = str(rec.seq)
                break
        if not ref_seq:
            raise ValueError(f"Reference ID {ref_id} not found in alignment.")
    else:
        ref_seq = str(alignment_records[0].seq)
        
    return map_alignment_to_raw_indices(ref_seq)
