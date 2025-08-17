"""
Inference script for RSNA Intracranial Aneurysm Detection
"""

import os
import yaml
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import warnings

from ..data.dataset import RSNADataset, create_dataloader
from ..models.architectures import create_model
from ..utils.metrics import calculate_all_metrics, print_metrics_summary, get_competition_target_columns


class RSNAPredictor:
    """
    Predictor class for RSNA Intracranial Aneurysm Detection.
    """
    
    def __init__(self, config_path: str, model_path: str):
        """
        Initialize the predictor.
        
        Args:
            config_path: Path to configuration file
            model_path: Path to trained model weights
        """
        self.config = self._load_config(config_path)
        self.device = torch.device(self.config['hardware']['device'])
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Test-time augmentation settings
        self.use_tta = self.config['evaluation'].get('test_time_augmentation', False)
        self.tta_transforms = self._get_tta_transforms() if self.use_tta else None
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load trained model."""
        # Create model architecture
        model = create_model(self.config['model'])
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Model loaded from {model_path}")
        print(f"Validation score: {checkpoint.get('val_score', 'N/A')}")
        
        return model
    
    def _get_tta_transforms(self) -> List:
        """Get test-time augmentation transforms."""
        # Define TTA transforms
        transforms = [
            # Original
            lambda x: x,
            # Horizontal flip
            lambda x: torch.flip(x, dims=[3]),
            # Vertical flip
            lambda x: torch.flip(x, dims=[4]),
            # 90 degree rotation
            lambda x: torch.rot90(x, k=1, dims=[3, 4]),
            # 180 degree rotation
            lambda x: torch.rot90(x, k=2, dims=[3, 4]),
            # 270 degree rotation
            lambda x: torch.rot90(x, k=3, dims=[3, 4]),
        ]
        
        return transforms
    
    def predict_single(self, image: torch.Tensor) -> np.ndarray:
        """
        Make prediction for a single image.
        
        Args:
            image: Input image tensor (1, C, D, H, W)
            
        Returns:
            Prediction probabilities
        """
        with torch.no_grad():
            if self.use_tta and self.tta_transforms:
                # Test-time augmentation
                predictions = []
                
                for transform in self.tta_transforms:
                    # Apply transform
                    transformed = transform(image)
                    
                    # Make prediction
                    output = self.model(transformed)
                    pred = torch.sigmoid(output)
                    
                    # Reverse transform for predictions
                    if transform != lambda x: x:  # If not identity transform
                        if 'flip' in str(transform):
                            pred = torch.flip(pred, dims=[1])
                        elif 'rot90' in str(transform):
                            k = int(str(transform).split('k=')[1].split(',')[0])
                            pred = torch.rot90(pred, k=4-k, dims=[1, 2])
                    
                    predictions.append(pred.cpu().numpy())
                
                # Average predictions
                final_pred = np.mean(predictions, axis=0)
            else:
                # No TTA
                output = self.model(image)
                final_pred = torch.sigmoid(output).cpu().numpy()
            
            return final_pred
    
    def predict_batch(self, test_loader) -> Tuple[np.ndarray, List[str]]:
        """
        Make predictions for a batch of images.
        
        Args:
            test_loader: DataLoader for test data
            
        Returns:
            Tuple of (predictions, series_instance_uids)
        """
        all_predictions = []
        series_instance_uids = []
        
        self.model.eval()
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Making predictions"):
                images = batch['image'].to(self.device)
                batch_series_uids = batch['series_instance_uid']
                
                # Make predictions
                batch_predictions = self.predict_single(images)
                
                all_predictions.append(batch_predictions)
                series_instance_uids.extend(batch_series_uids)
        
        # Concatenate all predictions
        all_predictions = np.concatenate(all_predictions, axis=0)
        
        return all_predictions, series_instance_uids
    
    def create_submission(self, predictions: np.ndarray, series_instance_uids: List[str]) -> pd.DataFrame:
        """
        Create submission DataFrame in the required format.
        
        Args:
            predictions: Model predictions (n_samples, n_classes)
            series_instance_uids: List of series instance UIDs
            
        Returns:
            Submission DataFrame
        """
        # Get actual competition target column names
        column_names = get_competition_target_columns()
        
        # Create DataFrame
        submission_df = pd.DataFrame(predictions, columns=column_names)
        submission_df.insert(0, 'SeriesInstanceUID', series_instance_uids)
        
        return submission_df
    
    def save_submission(self, submission_df: pd.DataFrame, output_path: str = None) -> str:
        """
        Save submission to CSV file.
        
        Args:
            submission_df: Submission DataFrame
            output_path: Output file path (optional)
            
        Returns:
            Path to saved file
        """
        if output_path is None:
            output_dir = self.config['paths'].get('submission_dir', 'submissions')
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'submission.csv')
        
        submission_df.to_csv(output_path, index=False)
        print(f"Submission saved to: {output_path}")
        
        return output_path
    
    def predict_test_set(self) -> pd.DataFrame:
        """
        Make predictions on the entire test set.
        
        Returns:
            Submission DataFrame
        """
        print("Loading test dataset...")
        
        # Create test dataset
        test_dataset = RSNADataset(
            csv_path=self.config['data']['test_csv_path'],
            data_dir=self.config['data']['test_data_path'],
            image_size=tuple(self.config['data']['image_size']),
            is_training=False
        )
        
        # Create test dataloader
        test_loader = create_dataloader(
            test_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['training']['num_workers'],
            pin_memory=True
        )
        
        print(f"Test dataset loaded: {len(test_dataset)} samples")
        
        # Make predictions
        print("Making predictions...")
        predictions, series_instance_uids = self.predict_batch(test_loader)
        
        print(f"Predictions completed: {predictions.shape}")
        
        # Create submission
        submission_df = self.create_submission(predictions, series_instance_uids)
        
        return submission_df
    
    def ensemble_predict(self, model_paths: List[str]) -> pd.DataFrame:
        """
        Make ensemble predictions using multiple models.
        
        Args:
            model_paths: List of paths to trained models
            
        Returns:
            Ensemble submission DataFrame
        """
        print(f"Making ensemble predictions with {len(model_paths)} models...")
        
        all_predictions = []
        series_instance_uids = None
        
        for i, model_path in enumerate(model_paths):
            print(f"Loading model {i+1}/{len(model_paths)}: {model_path}")
            
            # Load model
            model = self._load_model(model_path)
            model.to(self.device)
            model.eval()
            
            # Create test dataset and loader
            test_dataset = RSNADataset(
                csv_path=self.config['data']['test_csv_path'],
                data_dir=self.config['data']['test_data_path'],
                image_size=tuple(self.config['data']['image_size']),
                is_training=False
            )
            
            test_loader = create_dataloader(
                test_dataset,
                batch_size=self.config['training']['batch_size'],
                shuffle=False,
                num_workers=self.config['training']['num_workers'],
                pin_memory=True
            )
            
            # Make predictions
            predictions, batch_series_uids = self.predict_batch(test_loader)
            all_predictions.append(predictions)
            
            if series_instance_uids is None:
                series_instance_uids = batch_series_uids
        
        # Ensemble predictions
        ensemble_method = self.config['evaluation'].get('ensemble_method', 'mean')
        
        if ensemble_method == 'mean':
            final_predictions = np.mean(all_predictions, axis=0)
        elif ensemble_method == 'median':
            final_predictions = np.median(all_predictions, axis=0)
        elif ensemble_method == 'max':
            final_predictions = np.max(all_predictions, axis=0)
        else:
            raise ValueError(f"Unknown ensemble method: {ensemble_method}")
        
        print(f"Ensemble predictions completed: {final_predictions.shape}")
        
        # Create submission
        submission_df = self.create_submission(final_predictions, series_instance_uids)
        
        return submission_df


def main():
    """Main inference function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Make predictions with RSNA Aneurysm Detection Model')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model weights')
    parser.add_argument('--ensemble', type=str, nargs='+', help='Paths to models for ensemble (optional)')
    parser.add_argument('--output', type=str, help='Output submission file path (optional)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = RSNAPredictor(args.config, args.model)
    
    if args.ensemble:
        # Ensemble prediction
        submission_df = predictor.ensemble_predict(args.ensemble)
    else:
        # Single model prediction
        submission_df = predictor.predict_test_set()
    
    # Save submission
    output_path = predictor.save_submission(submission_df, args.output)
    
    print(f"\nSubmission file created successfully!")
    print(f"File: {output_path}")
    print(f"Shape: {submission_df.shape}")
    print(f"Columns: {list(submission_df.columns)}")
    
    # Display sample predictions
    print("\nSample predictions:")
    print(submission_df.head())
    
    # Basic statistics
    print("\nPrediction statistics:")
    for col in submission_df.columns[1:]:  # Skip SeriesInstanceUID
        print(f"{col}: mean={submission_df[col].mean():.4f}, std={submission_df[col].std():.4f}")


if __name__ == "__main__":
    main()
