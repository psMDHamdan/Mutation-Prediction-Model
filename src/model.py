import torch
import torch.nn as nn
from transformers import EsmModel
import logging

logger = logging.getLogger(__name__)

class HAMutationModel(nn.Module):
    def __init__(self, model_name="facebook/esm2_t6_8M_UR50D", num_classes=20):
        """
        Token-level classification model wrapped around ESM-2.
        Operates on sequences where a specific token is masked, and linearly predicts 
        the amino acid distribution belonging to the 20 typical biological amino acids.
        """
        super().__init__()
        logger.info(f"Initializing ESM-2 Backbone: {model_name}")
        self.esm = EsmModel.from_pretrained(model_name)
        
        # Token-level linear head (hidden_dim -> 20 classes)
        self.classifier = nn.Linear(self.esm.config.hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask, mask_idx=None):
        """
        Forward pass extracts the specific masked index tensor slice if provided.
        Otherwise it returns sequence-length logits natively.
        """
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # shape: (batch_size, seq_len, hidden_size)
        
        if mask_idx is not None:
            batch_size = input_ids.size(0)
            # Reshape indices to align cleanly for gather slicing
            # mask_idx shape prior: (batch_size,) -> (batch_size, 1, hidden_size)
            expanded_mask_idx = mask_idx.unsqueeze(1).unsqueeze(2).expand(batch_size, 1, sequence_output.size(-1))
            
            mask_hidden_states = torch.gather(sequence_output, 1, expanded_mask_idx).squeeze(1)
            
            # Predict specifically for the single token that was masked
            logits = self.classifier(mask_hidden_states)
            return logits
        else:
            # Returns logits for all tokens (useful during continuous inference mapping)
            logits = self.classifier(sequence_output)
            return logits
            
    def freeze_phase1(self):
        """
        Phase 1: Freezes the entire ESM backbone, optimizing only the linear classification head.
        """
        logger.info("Freezing ESM backbone for Phase 1 tuning.")
        for param in self.esm.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True
            
    def unfreeze_phase2(self, unfreeze_layers=2):
        """
        Phase 2: Unfreezes the last N transformer layers of the ESM backbone for deeper fine-tuning.
        """
        logger.info(f"Unfreezing last {unfreeze_layers} layers of ESM backbone for Phase 2.")
        
        # Head stays unfrozen
        for param in self.classifier.parameters():
            param.requires_grad = True
            
        total_layers = self.esm.config.num_hidden_layers
        
        for name, param in self.esm.named_parameters():
            if "encoder.layer" in name:
                parts = name.split(".")
                layer_idx = int(parts[2])
                if layer_idx >= (total_layers - unfreeze_layers):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            elif "contact_head" in name or "emb_layer_norm_after" in name:
                param.requires_grad = True
