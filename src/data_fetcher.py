import os
import subprocess
import logging
import re
from typing import List, Optional
from Bio import Entrez, SeqIO
from Bio.SeqRecord import SeqRecord

logger = logging.getLogger(__name__)

# IMPORTANT: User must set this email to a valid email address
Entrez.email = "hamdan@example.com" 

def fetch_ha_sequences(subtype: str = "H1N1", max_records: int = 500) -> List[SeqRecord]:
    """
    Fetches Influenza HA protein sequences from NCBI Protein database.
    """
    logger.info(f"Fetching up to {max_records} {subtype} HA sequences from NCBI...")
    
    term = f'"Influenza A virus"[Organism] AND hemagglutinin[Protein Name] AND {subtype}[All Fields] AND 500:600[Sequence Length]'
    
    try:
        handle = Entrez.esearch(db="protein", term=term, retmax=max_records)
        record = Entrez.read(handle)
        handle.close()
        
        id_list = record["IdList"]
        if not id_list:
            logger.warning("No records found.")
            return []
            
        logger.info(f"Found {len(id_list)} records. Downloading in chunks to avoid timeout limits...")
        
        seq_records = []
        chunk_size = 500
        for i in range(0, len(id_list), chunk_size):
            chunk = id_list[i:i+chunk_size]
            try:
                fetch_handle = Entrez.efetch(db="protein", id=chunk, rettype="gb", retmode="text")
                seq_records.extend(list(SeqIO.parse(fetch_handle, "gb")))
                fetch_handle.close()
                logger.info(f"Downloaded {len(seq_records)}/{len(id_list)} records...")
            except Exception as e:
                logger.error(f"Error fetching chunk {i}: {e}")
                
        return seq_records
    except Exception as e:
        logger.error(f"Error fetching from NCBI: {e}")
        return []

def extract_year_from_record(record: SeqRecord) -> Optional[int]:
    """
    Extract collection year from sequence features.
    """
    for f in record.features:
        if f.type == 'source':
            date_list = f.qualifiers.get('collection_date')
            if date_list:
                date_str = date_list[0]
                match = re.search(r'((?:19|20)\d{2})', date_str)
                if match:
                    return int(match.group(1))
    
    # Fallback to description
    match = re.search(r'(?:/|\b)((?:19|20)\d{2})\b', record.description)
    if match:
        return int(match.group(1))
    return None

def filter_sequences(records: List[SeqRecord], min_len: int = 500, max_len: int = 600) -> List[SeqRecord]:
    """
    Filters sequences based on:
    1. Length (500-600 amino acids)
    2. Removal of ambiguous residues (B, Z, J, X, *)
    3. Missing year data
    """
    logger.info(f"Filtering {len(records)} sequences...")
    valid_records = []
    
    invalid_patterns = re.compile(r'[BZJX\*]', re.IGNORECASE)
    
    seen_seqs = set()
    
    for record in records:
        seq_str = str(record.seq).upper()
        
        # 1. Length constraint
        if not (min_len <= len(seq_str) <= max_len):
            continue
            
        # 2. Ambiguity constraint
        if invalid_patterns.search(seq_str):
            continue
            
        # 3. Duplicate sequence removal
        if seq_str in seen_seqs:
            continue
        seen_seqs.add(seq_str)
        
        # 4. Extract Year
        year = extract_year_from_record(record)
        if not year:
            continue
            
        # Reformat ID to include year neatly for temporal splitting later
        # Format: Accession_Year
        # We replace any problematic pipes or spaces
        clean_id = record.id.split('|')[-1].replace(" ", "_").replace(":", "_")
        new_id = f"{clean_id}_{year}"
        record.id = new_id
        record.description = "" # clear to avoid fasta bloat
        valid_records.append(record)
        
    logger.info(f"Retained {len(valid_records)} sequences after basic filtering.")
    return valid_records

def run_cdhit(input_fasta: str, output_fasta: str, identity: float = 0.95):
    """
    Runs CD-HIT to cluster sequences at a specified identity threshold.
    """
    logger.info(f"Running CD-HIT at {identity*100}% identity threshold...")
    cmd = [
        "cd-hit",
        "-i", input_fasta,
        "-o", output_fasta,
        "-c", str(identity),
        "-n", "5",  # word length
        "-G", "1",
        "-g", "1",
        "-b", "20",
        "-M", "0",  # unlimited memory
        "-T", "0"   # auto threads
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info(f"CD-HIT completed. Output saved to {output_fasta}")
    except subprocess.CalledProcessError as e:
        logger.error("CD-HIT execution failed. Ensure cd-hit is installed.")
        raise e
    except FileNotFoundError:
        logger.error("CD-HIT executable not found in PATH.")
        raise FileNotFoundError("Please install cd-hit (e.g., 'sudo apt-get install cd-hit')")

def process_data(subtype: str = "H1N1", max_records: int = 1000, output_dir: str = "data"):
    """
    Full data acquisition pipeline:
    Fetch -> Filter -> CD-HIT -> Save
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Fetch
    raw_records = fetch_ha_sequences(subtype=subtype, max_records=max_records)
    if not raw_records:
        logger.error("No raw records fetched. Aborting processing.")
        return None
        
    # 2. Filter
    filtered_records = filter_sequences(raw_records)
    if not filtered_records:
        logger.error("No records survived filtering. Aborting processing.")
        return None
    
    # Save intermediate fasta for CD-HIT
    temp_fasta = os.path.join(output_dir, "temp_filtered.fasta")
    SeqIO.write(filtered_records, temp_fasta, "fasta")
    
    # 3. CD-HIT clustering
    final_fasta = os.path.join(output_dir, f"{subtype}_ha_clustered.fasta")
    run_cdhit(temp_fasta, final_fasta, identity=0.95)
    
    # Verify final count
    final_records = list(SeqIO.parse(final_fasta, "fasta"))
    logger.info(f"Final dataset contains {len(final_records)} representative sequences.")
    
    # Clean up temp files
    if os.path.exists(temp_fasta):
        os.remove(temp_fasta)
    clstr_file = f"{final_fasta}.clstr"
    if os.path.exists(clstr_file):
        os.remove(clstr_file)
        
    return final_fasta

