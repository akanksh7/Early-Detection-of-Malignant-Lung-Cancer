import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from torchvision import models, transforms
from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd

class ResNetFeatureExtractor(nn.Module):
    """ResNet50 backbone for CNN feature extraction"""
    def __init__(self, pretrained=True, freeze_layers=True):
        super(ResNetFeatureExtractor, self).__init__()
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        # Remove the final classification layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        # Optionally freeze early layers
        if freeze_layers:
            for name, param in self.features.named_parameters():
                if 'layer4' not in name:  # Only train layer4
                    param.requires_grad = False
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        # Feature dimension
        self.feature_dim = 2048
    
    def forward(self, x):
        """Extract CNN features from input images"""
        x = self.features(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        return x

class RadiomicsFeatureExtractor:
    """PyRadiomics-based feature extraction"""
    def __init__(self, settings=None):
        # Initialize radiomics extractor
        if settings is None:
            settings = {
                'binWidth': 25,
                'resampledPixelSpacing': None,
                'interpolator': sitk.sitkBSpline,
                'verbose': False
            }
        self.extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
        # Enable feature classes
        self.extractor.enableImageTypeByName('Original')
        self.extractor.enableFeatureClassByName('firstorder')
        self.extractor.enableFeatureClassByName('shape')
        self.extractor.enableFeatureClassByName('glcm')
        self.extractor.enableFeatureClassByName('gldm')
        self.extractor.enableFeatureClassByName('glrlm')
        self.extractor.enableFeatureClassByName('glszm')
        self.extractor.enableFeatureClassByName('ngtdm')
    
    def extract_features(self, image, mask):
        """Extract radiomic features from image and mask"""
        try:
            # Convert numpy arrays to SimpleITK images if needed
            if isinstance(image, np.ndarray):
                image = sitk.GetImageFromArray(image.astype(np.float32))
            if isinstance(mask, np.ndarray):
                mask = sitk.GetImageFromArray(mask.astype(np.uint8))
            # Extract features
            features = self.extractor.execute(image, mask)
            # Filter out non-numeric features (diagnostics)
            numeric_features = {}
            for key, value in features.items():
                if not key.startswith('diagnostics_') and isinstance(value, (int, float)):
                    numeric_features[key] = float(value)
            return numeric_features
        except Exception as e:
            print(f"Error extracting radiomic features: {e}")
            return {}

class FusionMLP(nn.Module):
    """Multi-layer perceptron for feature fusion"""
    def __init__(self, cnn_features=2048, radiomic_features=512, num_classes=2, dropout=0.5):
        super(FusionMLP, self).__init__()
        total_features = cnn_features + radiomic_features
        self.fusion_layers = nn.Sequential(
            nn.Linear(total_features, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, cnn_features, radiomic_features):
        """Forward pass through fusion network"""
        # Concatenate CNN and radiomic features
        fused_features = torch.cat([cnn_features, radiomic_features], dim=1)
        # Pass through MLP
        output = self.fusion_layers(fused_features)
        return output
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class NoduleX(nn.Module):
    """Complete NoduleX model combining CNN and Radiomics"""
    def __init__(self, num_classes=2, radiomic_features=512, pretrained=True):
        super(NoduleX, self).__init__()
        # CNN feature extractor
        self.cnn_extractor = ResNetFeatureExtractor(pretrained=pretrained)
        # Radiomic feature processing
        self.radiomic_processor = nn.Sequential(
            nn.Linear(1024, 512),  # Assume 1024 input radiomic features
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        # Fusion network
        self.fusion_net = FusionMLP(
            cnn_features=self.cnn_extractor.feature_dim,
            radiomic_features=radiomic_features,
            num_classes=num_classes
        )
    
    def forward(self, images, radiomic_features):
        """Forward pass through NoduleX model"""
        # Extract CNN features
        cnn_features = self.cnn_extractor(images)
        # Process radiomic features
        processed_radiomic = self.radiomic_processor(radiomic_features)
        # Fuse features and classify
        output = self.fusion_net(cnn_features, processed_radiomic)
        return output

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class NoduleXDataset(torch.utils.data.Dataset):
    """Dataset class for NoduleX training"""
    def __init__(self, image_paths, mask_paths, labels, radiomic_extractor, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.labels = labels
        self.radiomic_extractor = radiomic_extractor
        self.transform = transform
        # Pre-compute radiomic features
        self.radiomic_features = []
        self._precompute_radiomic_features()
    
    def _precompute_radiomic_features(self):
        """Pre-compute all radiomic features"""
        print("Pre-computing radiomic features...")
        for i, (img_path, mask_path) in enumerate(zip(self.image_paths, self.mask_paths)):
            # Load image and mask
            image = sitk.ReadImage(img_path)
            mask = sitk.ReadImage(mask_path)
            # Extract radiomic features
            features = self.radiomic_extractor.extract_features(image, mask)
            # Convert to numpy array
            feature_values = list(features.values())
            self.radiomic_features.append(np.array(feature_values, dtype=np.float32))
            if i % 100 == 0:
                print(f"Processed {i}/{len(self.image_paths)} cases")
        # Convert to numpy array and normalize
        self.radiomic_features = np.array(self.radiomic_features)
        # Z-score normalization
        self.radiomic_mean = np.mean(self.radiomic_features, axis=0)
        self.radiomic_std = np.std(self.radiomic_features, axis=0)
        self.radiomic_features = (self.radiomic_features - self.radiomic_mean) / (self.radiomic_std + 1e-8)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load and process image
        image = sitk.ReadImage(self.image_paths[idx])
        image_array = sitk.GetArrayFromImage(image)
        # Convert to 3-channel for pretrained CNN
        if len(image_array.shape) == 2:
            image_array = np.stack([image_array, image_array, image_array], axis=0)
        # Apply transforms
        if self.transform:
            image_array = self.transform(image_array)
        # Convert to tensor
        image_tensor = torch.tensor(image_array, dtype=torch.float32)
        # Get radiomic features
        radiomic_tensor = torch.tensor(self.radiomic_features[idx], dtype=torch.float32)
        # Get label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image_tensor, radiomic_tensor, label

def train_nodulex(model, train_loader, val_loader, num_epochs=150, device='cuda'):
    """Training function for NoduleX"""
    # Initialize loss and optimizer
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=15, verbose=True
    )
    
    best_auc = 0.0
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, radiomic_feat, labels) in enumerate(train_loader):
            images = images.to(device)
            radiomic_feat = radiomic_feat.to(device)
            labels = labels.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images, radiomic_feat)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}], Loss: {loss.item():.4f}')
        
        train_accuracy = 100.0 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for images, radiomic_feat, labels in val_loader:
                images = images.to(device)
                radiomic_feat = radiomic_feat.to(device)
                labels = labels.to(device)
                
                outputs = model(images, radiomic_feat)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                # Store for AUC calculation
                probs = F.softmax(outputs, dim=1)
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of malignant class
                all_labels.extend(labels.cpu().numpy())
        
        val_accuracy = 100.0 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Calculate AUC
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(all_labels, all_probs)
        
        print(f'Epoch [{epoch+1}/{num_epochs}]:')
        print(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%, Val AUC: {val_auc:.4f}')
        print('-' * 60)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_auc': best_auc,
            }, 'best_nodulex_model.pth')
            print(f'New best model saved with AUC: {best_auc:.4f}')
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
    
    return model, train_losses, val_losses

# Feature selection utility
def select_radiomic_features(radiomic_features, labels, k=512):
    """Select top-k radiomic features using ANOVA F-test"""
    selector = SelectKBest(score_func=f_classif, k=k)
    selected_features = selector.fit_transform(radiomic_features, labels)
    # Get selected feature indices
    selected_indices = selector.get_support(indices=True)
    return selected_features, selected_indices, selector

# Usage example
if __name__ == "__main__":
    # Initialize radiomic extractor
    radiomic_extractor = RadiomicsFeatureExtractor()
    
    # Initialize model
    model = NoduleX(num_classes=2, radiomic_features=512, pretrained=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"NoduleX model initialized with {sum(p.numel() for p in model.parameters())} parameters")
    print(f"CNN features: {model.cnn_extractor.feature_dim}")
    print(f"Radiomic features: 512 (after selection)")
    
    # Test forward pass
    batch_size = 4
    test_images = torch.randn(batch_size, 3, 224, 224).to(device)
    test_radiomic = torch.randn(batch_size, 1024).to(device)  # Before processing
    
    with torch.no_grad():
        output = model(test_images, test_radiomic)
    print(f"Test output shape: {output.shape}")
    print("Model ready for training!")