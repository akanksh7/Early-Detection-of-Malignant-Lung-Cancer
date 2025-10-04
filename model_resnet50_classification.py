import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
import cv2
from PIL import Image

class ResNet50Classifier(nn.Module):
    """ResNet50 for pulmonary nodule classification"""
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5, freeze_layers=0):
        super(ResNet50Classifier, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights='DEFAULT')
        
        # Freeze early layers if specified
        if freeze_layers > 0:
            layers_to_freeze = [
                self.backbone.conv1,
                self.backbone.bn1,
                self.backbone.layer1
            ]
            if freeze_layers > 1:
                layers_to_freeze.append(self.backbone.layer2)
            if freeze_layers > 2:
                layers_to_freeze.append(self.backbone.layer3)
                
            for layer in layers_to_freeze:
                for param in layer.parameters():
                    param.requires_grad = False
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        # Replace the final fully connected layer
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 4),
            nn.Linear(256, num_classes)
        )
        
        # Initialize the new layers
        self._initialize_fc_layers()
    
    def forward(self, x):
        """Forward pass through ResNet50"""
        return self.backbone(x)
    
    def extract_features(self, x):
        """Extract features from the penultimate layer"""
        # Forward pass through all layers except the final classification layer
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Pass through first few layers of the custom FC
        x = self.backbone.fc[0](x)  # Dropout
        x = self.backbone.fc[1](x)  # Linear
        x = self.backbone.fc[2](x)  # ReLU
        x = self.backbone.fc[3](x)  # Dropout
        x = self.backbone.fc[4](x)  # Linear
        x = self.backbone.fc[5](x)  # ReLU
        return x  # Return 256-dimensional features
    
    def _initialize_fc_layers(self):
        """Initialize the fully connected layers"""
        for m in self.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class NoduleClassificationDataset(Dataset):
    """Dataset for nodule classification"""
    def __init__(self, image_paths, labels, transform=None, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.augment = augment
        
        # Define augmentation transforms
        if augment:
            self.augment_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(degrees=15),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        
        # Handle different image loading scenarios
        if isinstance(image_path, str):
            # Load from file path
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # Assume it's already a numpy array
            image = image_path
        
        # Convert to 3-channel if grayscale
        if len(image.shape) == 2:
            image = np.stack([image, image, image], axis=2)
        
        # Apply augmentation if specified
        if self.augment and np.random.random() > 0.5:
            image = self.augment_transform(image)
        else:
            # Standard preprocessing
            if self.transform:
                image = self.transform(image)
            else:
                # Default transform
                image = transforms.ToTensor()(image)
        
        # Get label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label

class WeightedFocalLoss(nn.Module):
    """Weighted Focal Loss for handling class imbalance"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma  # Focusing parameter
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class ResNet50Trainer:
    """Trainer for ResNet50 Classification"""
    def __init__(self, model, device='cuda', class_weights=None):
        self.model = model.to(device)
        self.device = device
        
        # Set up loss function with class weights if provided
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
            self.criterion = WeightedFocalLoss(alpha=class_weights, gamma=2.0)
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.val_aucs = []
    
    def train_model(self, train_loader, val_loader, num_epochs=150,
                    initial_lr=0.001, weight_decay=1e-4):
        """Train the ResNet50 model with three-stage strategy"""
        
        # Stage 1: Feature extraction (frozen backbone)
        print("Stage 1: Feature extraction training...")
        self._freeze_backbone()
        optimizer1 = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=initial_lr, weight_decay=weight_decay
        )
        scheduler1 = torch.optim.lr_scheduler.StepLR(optimizer1, step_size=10, gamma=0.5)
        
        for epoch in range(30):
            self._train_epoch(train_loader, optimizer1, epoch + 1, 30, "Stage 1")
            val_metrics = self._validate_epoch(val_loader, epoch + 1, "Stage 1")
            scheduler1.step()
        
        # Stage 2: Fine-tuning last block
        print("\nStage 2: Fine-tuning last block...")
        self._unfreeze_last_block()
        optimizer2 = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=initial_lr * 0.1, weight_decay=weight_decay
        )
        scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=15, gamma=0.1)
        
        for epoch in range(50):
            self._train_epoch(train_loader, optimizer2, epoch + 31, 80, "Stage 2")
            val_metrics = self._validate_epoch(val_loader, epoch + 31, "Stage 2")
            scheduler2.step()
        
        # Stage 3: Full fine-tuning
        print("\nStage 3: Full fine-tuning...")
        self._unfreeze_all()
        optimizer3 = torch.optim.SGD(
            self.model.parameters(),
            lr=initial_lr * 0.01, momentum=0.9, weight_decay=weight_decay
        )
        scheduler3 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer3, T_max=70)
        
        best_auc = 0.0
        patience = 0
        max_patience = 15
        
        for epoch in range(70):
            self._train_epoch(train_loader, optimizer3, epoch + 81, 150, "Stage 3")
            val_metrics = self._validate_epoch(val_loader, epoch + 81, "Stage 3")
            scheduler3.step()
            
            # Early stopping based on AUC
            if val_metrics['auc'] > best_auc:
                best_auc = val_metrics['auc']
                patience = 0
                torch.save({
                    'epoch': epoch + 81,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer3.state_dict(),
                    'best_auc': best_auc,
                    'val_metrics': val_metrics
                }, 'best_resnet50_model.pth')
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"Early stopping triggered at epoch {epoch + 81}")
                    break
        
        print(f"\nTraining completed! Best validation AUC: {best_auc:.4f}")
        return self.model
    
    def _freeze_backbone(self):
        """Freeze all backbone parameters"""
        for name, param in self.model.backbone.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False
    
    def _unfreeze_last_block(self):
        """Unfreeze layer4 (last residual block)"""
        for param in self.model.backbone.layer4.parameters():
            param.requires_grad = True
    
    def _unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def _train_epoch(self, train_loader, optimizer, epoch, total_epochs, stage):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'{stage} - Epoch [{epoch}/{total_epochs}], Batch [{batch_idx}], Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total
        
        self.train_losses.append(epoch_loss)
        self.train_accuracies.append(epoch_acc)
        
        print(f'{stage} - Epoch [{epoch}/{total_epochs}] Training: Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.2f}%')
    
    def _validate_epoch(self, val_loader, epoch, stage):
        """Validate for one epoch"""
        self.model.eval()
        val_loss = 0.0
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()
                
                # Get probabilities and predictions
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities[:, 1].cpu().numpy())  # Prob of positive class
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        val_loss = val_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # Calculate AUC if we have both classes
        if len(set(all_labels)) > 1:
            auc = roc_auc_score(all_labels, all_probabilities)
        else:
            auc = 0.0
        
        # Calculate precision, recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='binary', zero_division=0
        )
        
        self.val_losses.append(val_loss)
        self.val_accuracies.append(accuracy * 100)
        self.val_aucs.append(auc)
        
        metrics = {
            'loss': val_loss,
            'accuracy': accuracy,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        print(f'{stage} - Epoch [{epoch}] Validation: Loss: {val_loss:.4f}, Acc: {accuracy*100:.2f}%, AUC: {auc:.4f}')
        return metrics
    
    def evaluate_model(self, test_loader):
        """Comprehensive model evaluation"""
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        all_labels = []
        all_features = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Get predictions
                outputs = self.model(images)
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                # Get features from penultimate layer
                features = self.model.extract_features(images)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_features.extend(features.cpu().numpy())
        
        # Calculate comprehensive metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        auc = roc_auc_score(all_labels, [prob[1] for prob in all_probabilities])
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='binary'
        )
        
        results = {
            'accuracy': accuracy,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': all_predictions,
            'probabilities': all_probabilities,
            'labels': all_labels,
            'features': np.array(all_features)
        }
        
        print("\nTest Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC: {auc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        return results
    
    def plot_training_history(self):
        """Plot training history"""
        plt.figure(figsize=(15, 5))
        
        # Plot loss
        plt.subplot(1, 3, 1)
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Plot accuracy
        plt.subplot(1, 3, 2)
        plt.plot(self.train_accuracies, label='Training Accuracy')
        plt.plot(self.val_accuracies, label='Validation Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        # Plot AUC
        plt.subplot(1, 3, 3)
        plt.plot(self.val_aucs, label='Validation AUC', color='green')
        plt.title('Validation AUC')
        plt.xlabel('Epoch')
        plt.ylabel('AUC')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('resnet50_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

# Utility functions
def create_data_transforms(input_size=224):
    """Create data transforms for training and validation"""
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_size, input_size)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Validation transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def calculate_class_weights(labels):
    """Calculate class weights for imbalanced datasets"""
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    return dict(zip(classes, weights))

# Usage example
if __name__ == "__main__":
    # Initialize model
    model = ResNet50Classifier(
        num_classes=2,
        pretrained=True,
        dropout_rate=0.5,
        freeze_layers=0
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Create transforms
    train_transform, val_transform = create_data_transforms(input_size=224)
    
    # Initialize trainer
    trainer = ResNet50Trainer(model, device)
    
    # Test forward pass
    test_input = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(test_input)
        features = model.extract_features(test_input)
    
    print(f"Output shape: {output.shape}")
    print(f"Feature shape: {features.shape}")
    print("ResNet50 model ready for training!")