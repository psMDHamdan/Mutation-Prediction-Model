import logging
import argparse
import sys
import os

# Ensure absolute local imports work well from CLI
sys.path.append(os.path.join(os.path.dirname(__file__)))

from data_fetcher import process_data
from bio_utils import run_mafft, filter_alignment, calculate_entropy_and_variable_regions
from dataset import temporal_split, HAMutationDataset
from model import HAMutationModel
from train import run_training
from evaluate import Baselines, evaluate_model

from Bio import SeqIO
import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Influenza HA Mutation Prediction Pipeline")
    parser.add_argument("--subtype", type=str, default="H1N1", choices=["H1N1", "H3N2"], help="Influenza subtype")
    parser.add_argument("--max_records", type=int, default=300, help="Max records from NCBI. (500+ recommended)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--fetch_only", action="store_true", help="Stop after data acquisition")
    parser.add_argument("--prep_only", action="store_true", help="Stop before training starts")
    parser.add_argument("--no_fetch", action="store_true", help="Skip fetching if data/ already populated")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initiating HA Mutation Prediction Pipeline. Processing on {device}")
    
    # 1. Fetch
    output_dir = "data"
    fasta_path = os.path.join(output_dir, f"{args.subtype}_ha_clustered.fasta")
    
    if not args.no_fetch:
        logger.info("1. Acquiring Data from NCBI...")
        fasta_path = process_data(subtype=args.subtype, max_records=args.max_records, output_dir=output_dir)
        if not fasta_path:
            logger.error("Failed to acquire data. Exiting.")
            return
            
    if args.fetch_only:
        logger.info("Fetch-only flag triggered. Stopping pipeline.")
        return
        
    # 2. MSA
    logger.info("2. Calling MAFFT for Alignment...")
    aligned_fasta = os.path.join(output_dir, f"{args.subtype}_aligned.fasta")
    run_mafft(fasta_path, aligned_fasta)
    
    # 3. Filter Alignment & Variable Region Identification
    logger.info("3. Identifying Shannon Entropy Variable Regions...")
    alignment_records = list(SeqIO.parse(aligned_fasta, "fasta"))
    clean_records = filter_alignment(alignment_records, max_gap_freq=0.25)
    
    alignment_strings = [str(r.seq).upper() for r in clean_records]
    entropies, variable_mask = calculate_entropy_and_variable_regions(alignment_strings)
    
    num_vars = variable_mask.sum()
    logger.info(f"Identified {num_vars} highly variable positions based on top 25% Shannon Entropy.")
    if num_vars == 0:
        logger.warning("No dynamic variable positions found. Consider running with larger --max_records.")
        return
        
    # 4. Temporal Split
    logger.info("4. Initiating Temporal Split (Pre-2020: Train, 2021/2022: Val, 2023+: Test)")
    train_recs, val_recs, test_recs = temporal_split(clean_records)
    
    if len(train_recs) == 0 or len(test_recs) == 0:
        logger.error(f"Insufficient temporal data: Train({len(train_recs)}), Test({len(test_recs)}). Run with larger --max_records.")
        return
        
    # 5. Dataset Gen
    logger.info("5. Constructing Continuous Masking Datasets")
    train_ds = HAMutationDataset(train_recs, variable_mask)
    val_ds = HAMutationDataset(val_recs, variable_mask)
    test_ds = HAMutationDataset(test_recs, variable_mask)
    
    if args.prep_only:
        logger.info("Data preparation successfully finished. Stopping before training.")
        return
        
    # 6. Model Init
    model = HAMutationModel()
    
    # 7. Training Phase
    logger.info("6. Initiating Deep Learning Phases...")
    best_model_path = run_training(
        model, train_ds, val_ds, 
        output_dir="checkpoints",
        epochs=args.epochs, 
        batch_size=args.batch_size, 
        device=device
    )
    
    # 8. Evaluation Phase
    logger.info("7. Evaluating ESM-2 vs PSSM/Freq Baselines...")
    # Load Best Weights
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    
    baselines = Baselines(train_ds)
    baseline_metrics = baselines.evaluate_baselines(test_ds)
    
    eval_metrics = evaluate_model(model, test_loader, baselines, entropies, device=device)
    
    logger.info("================ PIPELINE METRICS ================")
    logger.info(f"ESM-2 Top-1: {eval_metrics.get('acc_top1', 0):.4f} | Freq Top-1: {baseline_metrics.get('baseline_freq_top1', 0):.4f}")
    logger.info(f"ESM-2 Top-5: {eval_metrics.get('acc_top5', 0):.4f} | Freq Top-5: {baseline_metrics.get('baseline_freq_top5', 0):.4f}")
    logger.info(f"MCC Rating: {eval_metrics.get('mcc', 0):.4f}")
    logger.info(f"Calibration ECE: {eval_metrics.get('ece', 0):.4f}")
    logger.info(f"Mean True Mut LLR: {eval_metrics.get('mean_true_llr', 0):.4f} | Mean Random LLR: {eval_metrics.get('mean_random_llr', 0):.4f}")
    logger.info("=================================================")

if __name__ == "__main__":
    main()
