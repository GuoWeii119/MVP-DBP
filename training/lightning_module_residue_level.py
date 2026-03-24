import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as L
from torch.optim.lr_scheduler import StepLR
from architectures_residue_level import ResidueLevelDBPFuse_CLSOnly
from ntxent_loss import nt_bxent_loss
from metrics import calculate_metrics 

class ResidueLevelTrainer(L.LightningModule):
    def __init__(self, model_config, trainer_config):
        super().__init__()
        self.save_hyperparameters()
        self.trainer_config = trainer_config
        # Parse configuration
        m_cfg = model_config if isinstance(model_config, dict) else vars(model_config)
        self.model = ResidueLevelDBPFuse_CLSOnly(**m_cfg)
        self.validation_step_outputs = []
    
    def _get_config(self, key, default=None):
        """Handle dict/object config access in a unified way."""
        if isinstance(self.trainer_config, dict):
            return self.trainer_config.get(key, default)
        else:
            return getattr(self.trainer_config, key, default)

    def training_step(self, batch, batch_idx):
        _, (f1, f2, f3), mask, y, pos_indices = batch
        logits, embeddings = self.model(f1, f2, f3, mask)
        
        # Classification loss (logits + cross-entropy)
        main_loss = F.cross_entropy(logits, y.long())
        
        # Contrastive loss (optional)
        cl_weight = self._get_config('ntxent_weight', 0.2)
        if cl_weight > 0 and pos_indices.numel() > 0:
            cl_loss = nt_bxent_loss(embeddings, pos_indices, 
                                    temperature=self._get_config('ntxent_temperature', 0.5))
            loss = (1.0 - cl_weight) * main_loss + cl_weight * cl_loss
        else:
            loss = main_loss
            
        self.log('train_loss', loss, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        _, (f1, f2, f3), mask, y, _ = batch
        logits, _ = self.model(f1, f2, f3, mask)
        probs = F.softmax(logits, dim=-1)[:, 1]
        
        output = {"probs": probs.cpu().numpy(), "targets": y.cpu().numpy()}
        self.validation_step_outputs.append(output)
        return output

    def on_validation_epoch_end(self):
        all_probs = np.concatenate([x["probs"] for x in self.validation_step_outputs])
        all_targets = np.concatenate([x["targets"] for x in self.validation_step_outputs])
        
        # Threshold-based prediction
        threshold = self._get_config('threshold', 0.5)
        all_preds = (all_probs >= threshold).astype(int)
        
        # Metric computation
        metrics = calculate_metrics(all_probs, all_preds, all_targets)
        self.log_dict(metrics, prog_bar=True, sync_dist=True)
        
        # Print current learned fusion weights (for debugging)
        if hasattr(self.model, 'fusion_weights'):
            weights = torch.softmax(self.model.fusion_weights, dim=0)
            print(f"\nLearnable Weights -> ESM2: {weights[0]:.3f}, ProtBert: {weights[1]:.3f}, ProtT5: {weights[2]:.3f}")
        else:
            print(f"\n⚠️  Warning: Model does not have 'fusion_weights' attribute")
        
        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        lr = self._get_config('lr', 0.0001)
        weight_decay = self._get_config('weight_decay', 0.05)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Parse scheduler configuration
        scheduler_config = self._get_config('optimizer_scheduler', {})
        if isinstance(scheduler_config, dict):
            step_size = scheduler_config.get('step_size', 20)
            gamma = scheduler_config.get('gamma', 0.5)
        else:
            step_size = getattr(scheduler_config, 'step_size', 20)
            gamma = getattr(scheduler_config, 'gamma', 0.5)
        
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
        return [optimizer], [scheduler]

