import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
import numpy as np
import os

logger = logging.getLogger(__name__)

def compute_class_weights(dataset, num_classes=20) -> torch.Tensor:
    counts = np.zeros(num_classes)
    for sample in dataset.samples:
        label = sample[2]
        counts[label] += 1
    
    # Avoid div by zero
    counts[counts == 0] = 1.0 
    weights = 1.0 / counts
    weights = (weights / weights.sum()) * num_classes
    return torch.tensor(weights, dtype=torch.float)

def train_epoch(model, dataloader, optimizer, criterion, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mask_idx = batch["mask_idx"].to(device)
        targets = batch["targets"].to(device)
        
        optimizer.zero_grad()
        
        logits = model(input_ids, attention_mask, mask_idx=mask_idx)
        loss = criterion(logits, targets)
        
        loss.backward()
        # Gradient clipping enabled
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        
        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    return total_loss / len(dataloader), correct / total

def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            mask_idx = batch["mask_idx"].to(device)
            targets = batch["targets"].to(device)
            
            logits = model(input_ids, attention_mask, mask_idx=mask_idx)
            loss = criterion(logits, targets)
            
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
    return total_loss / len(dataloader), correct / total

def run_training(
    model, 
    train_dataset, 
    val_dataset, 
    output_dir="checkpoints",
    epochs=10, 
    batch_size=16, 
    lr=1e-3, 
    weight_decay=0.01,
    label_smoothing=0.05,
    device=None
):
    """
    Main training interface managing Phase1/Phase2 execution.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Starting Training Pipeline on {device}...")
    model.to(device)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Calculate class weights for unbalance resolving
    class_weights = compute_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    best_val_acc = 0.0
    save_path = os.path.join(output_dir, "best_model.pt")
    
    for epoch in range(epochs):
        # Two-phase freezing
        if epoch < 5:
            logger.info(f"--- Epoch {epoch+1}/{epochs}: Phase 1 (Head Only) ---")
            model.freeze_phase1()
        else:
            logger.info(f"--- Epoch {epoch+1}/{epochs}: Phase 2 (Unfrozen Last Transformers) ---")
            model.unfreeze_phase2(unfreeze_layers=2)
            
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        
        logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} || Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Checkpointing
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved new best model checkpoint to {save_path}.")
            
    logger.info(f"Training completed. Best Validation Accuracy: {best_val_acc:.4f}")
    return save_path
