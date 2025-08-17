"""
Training script for RSNA Intracranial Aneurysm Detection
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import Dict, List, Tuple, Optional
import wandb
from tqdm import tqdm
import warnings

from ..data.dataset import RSNADataset, create_dataloader
from ..models.architectures import create_model
from ..utils.metrics import calculate_all_metrics, print_metrics_summary, save_metrics_to_csv, get_competition_target_columns


class RSNAtrainer:
    """
    Trainer class for RSNA Intracranial Aneurysm Detection.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the trainer.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.device = torch.device(self.config['hardware']['device'])
        self.scaler = GradScaler() if self.config['hardware']['mixed_precision'] else None
        
        # Set random seeds
        torch.manual_seed(self.config['cv']['random_state'])
        np.random.seed(self.config['cv']['random_state'])
        
        # Initialize model
        self.model = create_model(self.config['model'])
        self.model.to(self.device)
        
        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Initialize loss function
        self.criterion = self._create_loss_function()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }
        
        # Initialize wandb if enabled
        if self.config.get('logging', {}).get('use_wandb', False):
            wandb.init(
                project="rsna-aneurysm-detection",
                config=self.config,
                name=f"{self.config['model']['name']}_{self.config['cv']['n_folds']}fold"
            )
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_config = self.config['optimizer']
        optimizer_name = optimizer_config['name']
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay'],
                betas=optimizer_config.get('betas', [0.9, 0.999]),
                eps=optimizer_config.get('eps', 1e-8)
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay'],
                betas=optimizer_config.get('betas', [0.9, 0.999]),
                eps=optimizer_config.get('eps', 1e-8)
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay'],
                momentum=optimizer_config.get('momentum', 0.9)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_config = self.config['training']['scheduler']
        scheduler_name = scheduler_config
        
        if scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config['training'].get('step_size', 30),
                gamma=self.config['training'].get('gamma', 0.1)
            )
        elif scheduler_name == 'cosine_annealing':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['training']['epochs']
            )
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=10,
                verbose=True
            )
        else:
            return None
    
    def _create_loss_function(self) -> Tuple[nn.Module, Optional[nn.Module]]:
        """Create loss function based on configuration."""
        loss_config = self.config['loss']
        primary_loss = loss_config['primary']
        secondary_loss = loss_config.get('secondary')
        
        if primary_loss == 'bce':
            primary_criterion = nn.BCEWithLogitsLoss(
                label_smoothing=loss_config.get('label_smoothing', 0.0)
            )
        else:
            raise ValueError(f"Unknown primary loss: {primary_loss}")
        
        if secondary_loss == 'focal':
            # Focal Loss implementation
            class FocalLoss(nn.Module):
                def __init__(self, alpha=1, gamma=2):
                    super().__init__()
                    self.alpha = alpha
                    self.gamma = gamma
                
                def forward(self, inputs, targets):
                    bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
                    pt = torch.exp(-bce_loss)
                    focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
                    return focal_loss.mean()
            
            secondary_criterion = FocalLoss(
                alpha=loss_config.get('focal_alpha', 0.25),
                gamma=loss_config.get('focal_gamma', 2.0)
            )
        else:
            secondary_criterion = None
        
        return primary_criterion, secondary_criterion
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, Dict]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(self.device)
            targets = batch['labels'].to(self.device)
            
            # Forward pass
            if self.scaler:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion[0](outputs, targets)
                    if self.criterion[1]:  # Secondary loss
                        loss += self.criterion[1](outputs, targets)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                if (batch_idx + 1) % self.config['training']['gradient_accumulation_steps'] == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(images)
                loss = self.criterion[0](outputs, targets)
                if self.criterion[1]:  # Secondary loss
                    loss += self.criterion[1](outputs, targets)
                
                loss.backward()
                
                if (batch_idx + 1) % self.config['training']['gradient_accumulation_steps'] == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Update progress bar
            total_loss += loss.item()
            progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
            
            # Store predictions and targets for metrics
            all_predictions.append(torch.sigmoid(outputs).detach().cpu())
            all_targets.append(targets.detach().cpu())
        
        # Calculate metrics
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        metrics = calculate_all_metrics(all_targets, all_predictions)
        avg_loss = total_loss / len(train_loader)
        
        return avg_loss, metrics
    
    def validate_epoch(self, val_loader: DataLoader, epoch: int) -> Tuple[float, Dict]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        progress_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
        
        with torch.no_grad():
            for batch in progress_bar:
                images = batch['image'].to(self.device)
                targets = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion[0](outputs, targets)
                if self.criterion[1]:  # Secondary loss
                    loss += self.criterion[1](outputs, targets)
                
                total_loss += loss.item()
                progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
                
                # Store predictions and targets
                all_predictions.append(torch.sigmoid(outputs).cpu())
                all_targets.append(targets.cpu())
        
        # Calculate metrics
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        
        metrics = calculate_all_metrics(all_targets, all_predictions)
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, metrics
    
    def train_fold(self, fold: int, train_dataset: RSNADataset, val_dataset: RSNADataset) -> Dict:
        """Train a single fold."""
        print(f"\n{'='*50}")
        print(f"Training Fold {fold + 1}/{self.config['cv']['n_folds']}")
        print(f"{'='*50}")
        
        # Create data loaders
        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['training']['num_workers'],
            pin_memory=True
        )
        
        val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['training']['num_workers'],
            pin_memory=True
        )
        
        # Training loop
        best_val_score = 0.0
        patience_counter = 0
        patience = self.config['training'].get('patience', 20)
        
        for epoch in range(self.config['training']['epochs']):
            # Training
            train_loss, train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_loss, val_metrics = self.validate_epoch(val_loader, epoch)
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            
            # Log to wandb
            if wandb.run:
                wandb.log({
                    f'fold_{fold}/train_loss': train_loss,
                    f'fold_{fold}/val_loss': val_loss,
                    f'fold_{fold}/train_score': train_metrics['mean_weighted_aucroc'],
                    f'fold_{fold}/val_score': val_metrics['mean_weighted_aucroc'],
                    f'fold_{fold}/epoch': epoch
                })
            
            # Print progress
            print(f"Epoch {epoch+1:3d} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Train Score: {train_metrics['mean_weighted_aucroc']:.4f} | "
                  f"Val Score: {val_metrics['mean_weighted_aucroc']:.4f}")
            
            # Early stopping check
            val_score = val_metrics['mean_weighted_aucroc']
            if val_score > best_val_score:
                best_val_score = val_score
                patience_counter = 0
                
                # Save best model
                model_path = os.path.join(
                    self.config['paths']['model_save_dir'],
                    f'best_model_fold_{fold}.pth'
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_score': val_score,
                    'config': self.config
                }, model_path)
                print(f"New best model saved with score: {val_score:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {patience} epochs without improvement")
                    break
        
        return {
            'best_val_score': best_val_score,
            'final_epoch': epoch + 1,
            'history': self.history.copy()
        }
    
    def train_with_cv(self) -> Dict:
        """Train with cross-validation."""
        print("Starting Cross-Validation Training")
        print(f"Number of folds: {self.config['cv']['n_folds']}")
        
        # Load data
        train_dataset = RSNADataset(
            csv_path=self.config['data']['train_csv_path'],
            data_dir=self.config['data']['train_data_path'],
            image_size=tuple(self.config['data']['image_size']),
            is_training=True
        )
        
        # Get labels for stratification - use the main target 'Aneurysm Present'
        stratify_column = 'Aneurysm Present'
        if stratify_column not in train_dataset.df.columns:
            warnings.warn(f"Stratification column '{stratify_column}' not found. Using first target column.")
            stratify_column = train_dataset.target_columns[0]
        
        labels = train_dataset.df[stratify_column].values
        
        # Initialize cross-validation
        skf = StratifiedKFold(
            n_splits=self.config['cv']['n_folds'],
            shuffle=True,
            random_state=self.config['cv']['random_state']
        )
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(train_dataset, labels)):
            print(f"\nFold {fold + 1}/{self.config['cv']['n_folds']}")
            
            # Create fold datasets
            train_fold = torch.utils.data.Subset(train_dataset, train_idx)
            val_fold = torch.utils.data.Subset(train_dataset, val_idx)
            
            # Train fold
            fold_result = self.train_fold(fold, train_fold, val_fold)
            fold_results.append(fold_result)
            
            print(f"Fold {fold + 1} completed. Best validation score: {fold_result['best_val_score']:.4f}")
        
        # Calculate overall results
        overall_results = self._calculate_overall_results(fold_results)
        
        # Save results
        self._save_training_results(fold_results, overall_results)
        
        return overall_results
    
    def _calculate_overall_results(self, fold_results: List[Dict]) -> Dict:
        """Calculate overall results across all folds."""
        scores = [result['best_val_score'] for result in fold_results]
        
        overall_results = {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'fold_results': fold_results
        }
        
        return overall_results
    
    def _save_training_results(self, fold_results: List[Dict], overall_results: Dict):
        """Save training results to files."""
        # Save fold results
        results_dir = os.path.join(self.config['paths']['model_save_dir'], 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Save overall results
        overall_path = os.path.join(results_dir, 'overall_results.yaml')
        with open(overall_path, 'w') as f:
            yaml.dump(overall_results, f, default_flow_style=False)
        
        # Save training history
        history_path = os.path.join(results_dir, 'training_history.yaml')
        with open(history_path, 'w') as f:
            yaml.dump(self.history, f, default_flow_style=False)
        
        print(f"\nTraining results saved to {results_dir}")
        print(f"Overall CV Score: {overall_results['mean_score']:.4f} ± {overall_results['std_score']:.4f}")


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train RSNA Aneurysm Detection Model')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--fold', type=int, default=None, help='Train specific fold (optional)')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = RSNAtrainer(args.config)
    
    if args.fold is not None:
        # Train specific fold
        print(f"Training fold {args.fold}")
        # Implementation for single fold training
        pass
    else:
        # Train with cross-validation
        results = trainer.train_with_cv()
        print("Training completed!")
        print(f"Final CV Score: {results['mean_score']:.4f} ± {results['std_score']:.4f}")


if __name__ == "__main__":
    main()
