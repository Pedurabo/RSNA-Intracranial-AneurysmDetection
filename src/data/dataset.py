"""
Dataset classes for RSNA Intracranial Aneurysm Detection
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional, Union
import nibabel as nib
import SimpleITK as sitk
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
import pydicom


class RSNADataset(Dataset):
    """
    Dataset class for RSNA Intracranial Aneurysm Detection.
    Supports multiple imaging modalities: CTA, MRA, T1 post-contrast, T2
    """
    
    def __init__(self, 
                 csv_path: str,
                 data_dir: str,
                 image_size: Tuple[int, int, int] = (128, 128, 128),
                 modalities: List[str] = None,
                 transform: Optional[A.Compose] = None,
                 is_training: bool = True,
                 target_columns: List[str] = None):
        """
        Initialize the dataset.
        
        Args:
            csv_path: Path to the CSV file with labels
            data_dir: Directory containing the image data
            image_size: Target size for 3D volumes (D, H, W)
            modalities: List of modalities to load
            transform: Albumentations transforms
            is_training: Whether this is for training (affects augmentations)
            target_columns: List of target column names
        """
        self.csv_path = csv_path
        self.data_dir = data_dir
        self.image_size = image_size
        self.modalities = modalities or ["CTA", "MRA", "MRI T1post", "MRI T2"]
        self.transform = transform
        self.is_training = is_training
        
        # Load CSV data
        self.df = pd.read_csv(csv_path)
        
        # Set target columns based on actual competition data
        if target_columns is None:
            # Actual target columns from the competition
            self.target_columns = [
                'Left Infraclinoid Internal Carotid Artery',
                'Right Infraclinoid Internal Carotid Artery',
                'Left Supraclinoid Internal Carotid Artery',
                'Right Supraclinoid Internal Carotid Artery',
                'Left Middle Cerebral Artery',
                'Right Middle Cerebral Artery',
                'Anterior Communicating Artery',
                'Left Anterior Cerebral Artery',
                'Right Anterior Cerebral Artery',
                'Left Posterior Communicating Artery',
                'Right Posterior Communicating Artery',
                'Basilar Tip',
                'Other Posterior Circulation',
                'Aneurysm Present'  # Main target (weight 13)
            ]
        else:
            self.target_columns = target_columns
        
        # Filter columns that exist in the dataframe
        self.target_columns = [col for col in self.target_columns if col in self.df.columns]
        
        # Set default transforms
        if self.transform is None:
            self.transform = self._get_default_transforms()
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing image and labels
        """
        row = self.df.iloc[idx]
        
        # Load image data
        image = self._load_image(row)
        
        # Load labels
        labels = self._load_labels(row)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Convert to tensor if not already
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
        
        # Ensure correct shape and type
        if len(image.shape) == 3:
            image = image.unsqueeze(0)  # Add channel dimension
        
        return {
            'image': image,
            'labels': torch.tensor(labels, dtype=torch.float32),
            'series_instance_uid': row.get('SeriesInstanceUID', str(idx)),
            'modality': row.get('Modality', 'unknown'),
            'patient_age': row.get('PatientAge', 0),
            'patient_sex': row.get('PatientSex', 'unknown')
        }
    
    def _load_image(self, row: pd.Series) -> np.ndarray:
        """
        Load image data for a given row.
        
        Args:
            row: DataFrame row containing image information
            
        Returns:
            Loaded image as numpy array
        """
        # Get SeriesInstanceUID for this row
        series_uid = row.get('SeriesInstanceUID', 'unknown')
        
        # Construct path to series folder
        series_path = os.path.join(self.data_dir, 'series', series_uid)
        
        if not os.path.exists(series_path):
            warnings.warn(f"Series folder not found: {series_path}")
            # Return zero-filled array as fallback
            return np.zeros(self.image_size, dtype=np.float32)
        
        # Load DICOM series
        try:
            image = self._load_dicom_series(series_path)
        except Exception as e:
            warnings.warn(f"Error loading DICOM series {series_path}: {e}")
            return np.zeros(self.image_size, dtype=np.float32)
        
        # Preprocess image
        image = self._preprocess_image(image)
        
        return image
    
    def _load_dicom_series(self, series_path: str) -> np.ndarray:
        """
        Load a series of DICOM files.
        
        Args:
            series_path: Path to series folder containing DICOM files
            
        Returns:
            3D volume as numpy array
        """
        # Get all DICOM files in the series folder
        dicom_files = [f for f in os.listdir(series_path) if f.endswith('.dcm')]
        dicom_files.sort()  # Sort to maintain slice order
        
        if not dicom_files:
            raise ValueError(f"No DICOM files found in {series_path}")
        
        # Load first DICOM to get metadata
        first_dcm_path = os.path.join(series_path, dicom_files[0])
        first_dcm = pydicom.dcmread(first_dcm_path)
        
        # Get image dimensions
        rows = first_dcm.Rows
        cols = first_dcm.Columns
        
        # Load all slices
        slices = []
        for filename in dicom_files:
            dcm_path = os.path.join(series_path, filename)
            dcm = pydicom.dcmread(dcm_path)
            
            # Get pixel data
            pixel_array = dcm.pixel_array
            
            # Apply rescale slope and intercept if available
            if hasattr(dcm, 'RescaleSlope') and hasattr(dcm, 'RescaleIntercept'):
                pixel_array = pixel_array * dcm.RescaleSlope + dcm.RescaleIntercept
            
            slices.append(pixel_array)
        
        # Stack slices to create 3D volume
        volume = np.stack(slices, axis=0)
        
        return volume
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess the loaded image.
        
        Args:
            image: Raw image array
            
        Returns:
            Preprocessed image
        """
        # Ensure 3D
        if len(image.shape) == 2:
            image = image[np.newaxis, :, :]
        elif len(image.shape) > 3:
            # Take first channel if more than 3D
            image = image[0]
        
        # Normalize to [0, 1] using window/level technique
        # For medical images, we often use specific window settings
        if image.max() > 0:
            # Clip to reasonable range for medical images
            p2, p98 = np.percentile(image, (2, 98))
            image = np.clip(image, p2, p98)
            
            # Normalize to [0, 1]
            image = (image - image.min()) / (image.max() - image.min())
        
        # Resize to target size
        image = self._resize_volume(image, self.image_size)
        
        return image.astype(np.float32)
    
    def _resize_volume(self, volume: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        """
        Resize a 3D volume to target size.
        
        Args:
            volume: Input 3D volume
            target_size: Target size (D, H, W)
            
        Returns:
            Resized volume
        """
        from scipy.ndimage import zoom
        
        # Calculate zoom factors
        zoom_factors = [
            target_size[0] / volume.shape[0],
            target_size[1] / volume.shape[1],
            target_size[2] / volume.shape[2]
        ]
        
        # Resize volume
        resized = zoom(volume, zoom_factors, order=1)
        
        return resized
    
    def _load_labels(self, row: pd.Series) -> List[float]:
        """
        Load labels for a given row.
        
        Args:
            row: DataFrame row
            
        Returns:
            List of label values
        """
        labels = []
        for col in self.target_columns:
            if col in row:
                value = row[col]
                # Convert to float, handling various data types
                if pd.isna(value):
                    labels.append(0.0)
                else:
                    labels.append(float(value))
            else:
                labels.append(0.0)
        
        return labels
    
    def _get_default_transforms(self) -> A.Compose:
        """
        Get default transforms for the dataset.
        
        Returns:
            Albumentations compose object
        """
        if self.is_training:
            # Training transforms with augmentations
            transforms = A.Compose([
                A.Rotate(limit=15, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
                A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=0.3),
                ToTensorV2()
            ])
        else:
            # Validation/test transforms (no augmentation)
            transforms = A.Compose([
                ToTensorV2()
            ])
        
        return transforms


class RSNA3DDataset(RSNADataset):
    """
    Specialized dataset class for 3D medical imaging data.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Override transforms for 3D data
        if self.transform is None:
            self.transform = self._get_3d_transforms()
    
    def _get_3d_transforms(self) -> A.Compose:
        """
        Get 3D-specific transforms.
        
        Returns:
            Albumentations compose object
        """
        if self.is_training:
            # 3D training transforms
            transforms = A.Compose([
                A.Rotate(limit=15, p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                ToTensorV2()
            ])
        else:
            # 3D validation/test transforms
            transforms = A.Compose([
                ToTensorV2()
            ])
        
        return transforms


class RSNADatasetWithSegmentations(RSNADataset):
    """
    Dataset class that also loads vessel segmentations when available.
    """
    
    def __init__(self, *args, segmentation_dir: str = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.segmentation_dir = segmentation_dir
    
    def _load_segmentation(self, series_uid: str) -> Optional[np.ndarray]:
        """
        Load vessel segmentation if available.
        
        Args:
            series_uid: Series instance UID
            
        Returns:
            Segmentation array or None if not available
        """
        if self.segmentation_dir is None:
            return None
        
        segmentation_path = os.path.join(self.segmentation_dir, f"{series_uid}.nii.gz")
        
        if not os.path.exists(segmentation_path):
            return None
        
        try:
            # Load NIfTI segmentation
            seg_img = nib.load(segmentation_path)
            segmentation = seg_img.get_fdata()
            
            # Resize to match image size
            segmentation = self._resize_volume(segmentation, self.image_size)
            
            return segmentation.astype(np.float32)
        except Exception as e:
            warnings.warn(f"Error loading segmentation {segmentation_path}: {e}")
            return None
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get item with optional segmentation."""
        item = super().__getitem__(idx)
        
        # Add segmentation if available
        series_uid = item['series_instance_uid']
        segmentation = self._load_segmentation(series_uid)
        
        if segmentation is not None:
            item['segmentation'] = torch.from_numpy(segmentation).float()
        
        return item


def create_dataloader(dataset: RSNADataset, 
                     batch_size: int = 8,
                     shuffle: bool = True,
                     num_workers: int = 4,
                     pin_memory: bool = True) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory for faster GPU transfer
        
    Returns:
        DataLoader instance
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
