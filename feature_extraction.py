"""
Feature extraction for Phase 3: Traditional CV features + Deep Learning features
"""
import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from tqdm import tqdm
from skimage import feature, measure, segmentation
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
import pickle

from config import *
from model import create_model
from dataset import DermoscopicDataset, get_transforms

class ImageFeatureExtractor:
    """Extract traditional computer vision features from images"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        
    def extract_color_features(self, image):
        """Extract color-based features"""
        features = []
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Color histograms
        if COLOR_HIST_BINS > 0:
            for i, img in enumerate([image, hsv, lab]):
                for channel in range(3):
                    hist = cv2.calcHist([img], [channel], None, [COLOR_HIST_BINS], [0, 256])
                    hist = hist.flatten() / hist.sum()  # Normalize
                    features.extend(hist)
        
        # Color moments (mean, std, skew, kurtosis)
        if COLOR_MOMENTS:
            for img in [image, hsv, lab]:
                for channel in range(3):
                    ch = img[:, :, channel].flatten()
                    features.extend([
                        np.mean(ch),
                        np.std(ch),
                        self._skewness(ch),
                        self._kurtosis(ch)
                    ])
        
        # Dominant colors (K-means clustering)
        features.extend(self._extract_dominant_colors(image, k=5))
        
        return np.array(features)
    
    def extract_texture_features(self, image):
        """Extract texture features using GLCM"""
        features = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # GLCM features
        for distance in GLCM_DISTANCES:
            for angle in np.radians(GLCM_ANGLES):
                # Compute GLCM
                glcm = graycomatrix(
                    gray, distances=[distance], angles=[angle],
                    levels=256, symmetric=True, normed=True
                )
                
                # Extract properties
                for prop in GLCM_PROPERTIES:
                    value = graycoprops(glcm, prop)[0, 0]
                    features.append(value)
        
        # Local Binary Pattern (LBP)
        lbp = feature.local_binary_pattern(gray, P=24, R=3, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26))
        lbp_hist = lbp_hist / lbp_hist.sum()  # Normalize
        features.extend(lbp_hist)
        
        # Gabor filters
        gabor_features = self._extract_gabor_features(gray)
        features.extend(gabor_features)
        
        return np.array(features)
    
    def extract_shape_features(self, image):
        """Extract shape-based features"""
        features = []
        
        # Convert to grayscale and threshold to get lesion mask
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Use Otsu's thresholding to segment lesion
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour (assumed to be the lesion)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Basic shape features
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Avoid division by zero
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
            else:
                circularity = 0
            
            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(largest_contour)
            aspect_ratio = w / h if h > 0 else 0
            
            # Convex hull
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # Moments
            moments = cv2.moments(largest_contour)
            
            features = [
                area / (image.shape[0] * image.shape[1]),  # Normalized area
                perimeter / (2 * (image.shape[0] + image.shape[1])),  # Normalized perimeter
                circularity,
                aspect_ratio,
                solidity,
                moments['m00'],  # Area (redundant but useful)
                moments['m10'] / moments['m00'] if moments['m00'] > 0 else 0,  # Centroid x
                moments['m01'] / moments['m00'] if moments['m00'] > 0 else 0,  # Centroid y
            ]
        else:
            # No contours found, return zeros
            features = [0.0] * 8
        
        return np.array(features)
    
    def _skewness(self, data):
        """Calculate skewness"""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)
    
    def _kurtosis(self, data):
        """Calculate kurtosis"""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def _extract_dominant_colors(self, image, k=5):
        """Extract dominant colors using K-means"""
        data = image.reshape((-1, 3))
        data = np.float32(data)
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Calculate color percentages
        unique, counts = np.unique(labels, return_counts=True)
        percentages = counts / len(labels)
        
        # Flatten centers and percentages
        features = []
        for i in range(k):
            if i < len(centers):
                features.extend(centers[i])  # RGB values
                features.append(percentages[i] if i < len(percentages) else 0)  # Percentage
            else:
                features.extend([0, 0, 0, 0])  # Padding
        
        return features
    
    def _extract_gabor_features(self, gray_image):
        """Extract Gabor filter features"""
        features = []
        
        # Gabor filter parameters
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, 45, 90, 135]
        
        for freq in frequencies:
            for angle in angles:
                # Apply Gabor filter
                real, _ = feature.gabor(gray_image, frequency=freq, theta=np.radians(angle))
                
                # Extract statistics
                features.extend([
                    np.mean(real),
                    np.std(real),
                    np.max(real),
                    np.min(real)
                ])
        
        return features

class DeepFeatureExtractor:
    """Extract deep learning features from trained models"""
    
    def __init__(self, model_path, device):
        self.device = device
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _load_model(self, model_path):
        """Load trained model"""
        model = create_model(device=self.device)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
    
    def extract_features(self, dataset, batch_size=16):
        """Extract deep features from dataset"""
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True
        )
        
        all_features = []
        all_labels = []
        all_metadata = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Extracting deep features"):
                images = batch['image'].to(self.device)
                metadata = batch['metadata'].to(self.device)
                labels = batch['label']
                
                # Extract features using the model's get_features method
                features = self.model.get_features(images, metadata)
                
                all_features.append(features)
                all_labels.extend(labels.numpy())
                all_metadata.extend(metadata.cpu().numpy())
        
        return np.vstack(all_features), np.array(all_labels), np.array(all_metadata)

class MetadataFeatureEngineer:
    """Engineer additional features from metadata"""
    
    def __init__(self):
        pass
    
    def engineer_features(self, df):
        """Create engineered metadata features"""
        engineered_df = df.copy()
        
        # Age-based features
        engineered_df['age_squared'] = engineered_df['age'] ** 2
        engineered_df['age_log'] = np.log1p(engineered_df['age'])
        
        # Age bins
        engineered_df['age_bin_0_20'] = (engineered_df['age'] <= 20).astype(int)
        engineered_df['age_bin_20_40'] = ((engineered_df['age'] > 20) & (engineered_df['age'] <= 40)).astype(int)
        engineered_df['age_bin_40_60'] = ((engineered_df['age'] > 40) & (engineered_df['age'] <= 60)).astype(int)
        engineered_df['age_bin_60_80'] = ((engineered_df['age'] > 60) & (engineered_df['age'] <= 80)).astype(int)
        engineered_df['age_bin_80_plus'] = (engineered_df['age'] > 80).astype(int)
        
        # Interaction features
        engineered_df['age_gender_interaction'] = engineered_df['age_norm'] * engineered_df['gender_enc']
        engineered_df['age_location_interaction'] = engineered_df['age_norm'] * engineered_df['location_enc']
        
        # High-risk indicators
        engineered_df['high_risk_age'] = (engineered_df['age'] > 50).astype(int)
        engineered_df['elderly'] = (engineered_df['age'] > 70).astype(int)
        
        # Location-based features
        location_mapping = {
            'Head': 1, 'Neck': 1,  # High sun exposure
            'Torso': 2, 'Back': 2,  # Medium sun exposure
            'Upper extremity': 3, 'Lower extremity': 3,  # Variable exposure
            'Palms/Soles': 4, 'Genital': 4  # Low sun exposure
        }
        
        engineered_df['sun_exposure_risk'] = engineered_df['location'].map(location_mapping).fillna(0)
        
        return engineered_df

def extract_all_features(df, images_dir, model_path=None, save_path='extracted_features.pkl'):
    """Extract all features: traditional CV + deep learning + metadata"""
    
    print("="*60)
    print("PHASE 3: FEATURE EXTRACTION")
    print("="*60)
    
    # Initialize extractors
    image_extractor = ImageFeatureExtractor()
    metadata_engineer = MetadataFeatureEngineer()
    
    # Engineer metadata features
    print("Engineering metadata features...")
    engineered_df = metadata_engineer.engineer_features(df)
    
    # Extract traditional image features
    print("Extracting traditional image features...")
    
    all_color_features = []
    all_texture_features = []
    all_shape_features = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
        img_path = os.path.join(images_dir, f"{row['imgFName']}.jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(images_dir, f"{row['imgFName']}.png")
        
        try:
            # Load image
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (512, 512))
            
            # Extract features
            if EXTRACT_COLOR_FEATURES:
                color_features = image_extractor.extract_color_features(image)
                all_color_features.append(color_features)
            
            if EXTRACT_TEXTURE_FEATURES:
                texture_features = image_extractor.extract_texture_features(image)
                all_texture_features.append(texture_features)
            
            if EXTRACT_SHAPE_FEATURES:
                shape_features = image_extractor.extract_shape_features(image)
                all_shape_features.append(shape_features)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            # Add zero features for failed images
            if EXTRACT_COLOR_FEATURES:
                all_color_features.append(np.zeros(576))  # Approximate size
            if EXTRACT_TEXTURE_FEATURES:
                all_texture_features.append(np.zeros(100))  # Approximate size
            if EXTRACT_SHAPE_FEATURES:
                all_shape_features.append(np.zeros(8))
    
    # Extract deep learning features
    deep_features = None
    if model_path and os.path.exists(model_path):
        print("Extracting deep learning features...")
        
        # Create dataset
        transform = get_transforms(is_training=False)
        dataset = DermoscopicDataset(df, images_dir, transform, is_training=False)
        
        # Extract features
        deep_extractor = DeepFeatureExtractor(model_path, DEVICE)
        deep_features, labels, metadata_features = deep_extractor.extract_features(dataset)
        
        print(f"Deep features shape: {deep_features.shape}")
    
    # Combine all features
    feature_dict = {
        'metadata': engineered_df,
        'labels': df['label'].values
    }
    
    if EXTRACT_COLOR_FEATURES and all_color_features:
        feature_dict['color_features'] = np.array(all_color_features)
        print(f"Color features shape: {feature_dict['color_features'].shape}")
    
    if EXTRACT_TEXTURE_FEATURES and all_texture_features:
        feature_dict['texture_features'] = np.array(all_texture_features)
        print(f"Texture features shape: {feature_dict['texture_features'].shape}")
    
    if EXTRACT_SHAPE_FEATURES and all_shape_features:
        feature_dict['shape_features'] = np.array(all_shape_features)
        print(f"Shape features shape: {feature_dict['shape_features'].shape}")
    
    if deep_features is not None:
        feature_dict['deep_features'] = deep_features
        print(f"Deep features shape: {deep_features.shape}")
    
    # Save features
    with open(save_path, 'wb') as f:
        pickle.dump(feature_dict, f)
    
    print(f"All features saved to {save_path}")
    
    return feature_dict

def load_features(feature_path):
    """Load extracted features"""
    with open(feature_path, 'rb') as f:
        return pickle.load(f)

def combine_features(feature_dict, include_deep=True, include_traditional=True, include_metadata=True):
    """Combine different types of features into a single matrix"""
    
    features_list = []
    feature_names = []
    
    # Metadata features
    if include_metadata and 'metadata' in feature_dict:
        metadata_df = feature_dict['metadata']
        
        # Select numerical columns
        numerical_cols = metadata_df.select_dtypes(include=[np.number]).columns
        metadata_features = metadata_df[numerical_cols].values
        
        features_list.append(metadata_features)
        feature_names.extend([f"meta_{col}" for col in numerical_cols])
    
    # Traditional image features
    if include_traditional:
        if 'color_features' in feature_dict:
            features_list.append(feature_dict['color_features'])
            feature_names.extend([f"color_{i}" for i in range(feature_dict['color_features'].shape[1])])
        
        if 'texture_features' in feature_dict:
            features_list.append(feature_dict['texture_features'])
            feature_names.extend([f"texture_{i}" for i in range(feature_dict['texture_features'].shape[1])])
        
        if 'shape_features' in feature_dict:
            features_list.append(feature_dict['shape_features'])
            feature_names.extend([f"shape_{i}" for i in range(feature_dict['shape_features'].shape[1])])
    
    # Deep learning features
    if include_deep and 'deep_features' in feature_dict:
        features_list.append(feature_dict['deep_features'])
        feature_names.extend([f"deep_{i}" for i in range(feature_dict['deep_features'].shape[1])])
    
    # Combine all features
    if features_list:
        combined_features = np.hstack(features_list)
        print(f"Combined features shape: {combined_features.shape}")
        return combined_features, feature_names
    else:
        raise ValueError("No features to combine!")

if __name__ == "__main__":
    # Example usage
    import pandas as pd
    
    # Load data
    df = pd.read_csv(META_FILE)
    
    # Extract features
    features = extract_all_features(
        df, IMAGES_DIR, 
        model_path='best_progressive_model.pth',
        save_path='all_features.pkl'
    )
    
    # Combine features
    X, feature_names = combine_features(features)
    y = features['labels']
    
    print(f"Final feature matrix: {X.shape}")
    print(f"Labels: {y.shape}")
    print(f"Feature names: {len(feature_names)}")