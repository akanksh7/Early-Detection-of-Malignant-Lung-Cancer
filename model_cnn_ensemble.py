import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np
from collections import OrderedDict
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class ResNet50Classifier(nn.Module):
    """ResNet50 based classifier"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(ResNet50Classifier, self).__init__()
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        # Modify the final layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class DenseNet121Classifier(nn.Module):
    """DenseNet121 based classifier"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(DenseNet121Classifier, self).__init__()
        # Load pretrained DenseNet121
        self.backbone = models.densenet121(pretrained=pretrained)
        # Modify the final layer
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class EfficientNetB3Classifier(nn.Module):
    """EfficientNet-B3 based classifier"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(EfficientNetB3Classifier, self).__init__()
        try:
            import efficientnet_pytorch
            self.backbone = efficientnet_pytorch.EfficientNet.from_pretrained(
                'efficientnet-b3', num_classes=num_classes
            ) if pretrained else efficientnet_pytorch.EfficientNet.from_name(
                'efficientnet-b3', num_classes=num_classes
            )
        except ImportError:
            print("EfficientNet not available, using ResNet50 as substitute")
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(num_features, num_classes)
            )
    
    def forward(self, x):
        return self.backbone(x)

class VGG16Classifier(nn.Module):
    """VGG16 based classifier with multi-scale features"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(VGG16Classifier, self).__init__()
        # Load pretrained VGG16
        vgg = models.vgg16(pretrained=pretrained)
        # Extract features
        self.features = vgg.features
        # Custom classifier with multi-scale
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class InceptionV3Classifier(nn.Module):
    """InceptionV3 based classifier"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(InceptionV3Classifier, self).__init__()
        # Load pretrained InceptionV3
        self.backbone = models.inception_v3(pretrained=pretrained, aux_logits=False)
        # Modify the final layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class CNNEnsemble(nn.Module):
    """Ensemble of CNN models for robust classification"""
    def __init__(self, num_classes=2, ensemble_weights=None):
        super(CNNEnsemble, self).__init__()
        # Initialize individual models
        self.models = nn.ModuleDict({
            'resnet50_axial': ResNet50Classifier(num_classes),
            'resnet50_coronal': ResNet50Classifier(num_classes),
            'densenet121': DenseNet121Classifier(num_classes),
            'efficientnet_b3': EfficientNetB3Classifier(num_classes),
            'vgg16_multi': VGG16Classifier(num_classes),
            'inception_v3': InceptionV3Classifier(num_classes)
        })
        
        # Ensemble weights (learned or predefined)
        if ensemble_weights is None:
            # Equal weighting initially
            ensemble_weights = {
                'resnet50_axial': 1.0,
                'resnet50_coronal': 1.0,
                'densenet121': 1.0,
                'efficientnet_b3': 1.0,
                'vgg16_multi': 1.0,
                'inception_v3': 1.0
            }
        
        self.ensemble_weights = nn.ParameterDict({
            name: nn.Parameter(torch.tensor(weight, dtype=torch.float32))
            for name, weight in ensemble_weights.items()
        })
        
        self.num_models = len(self.models)
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, x, model_outputs=None):
        """
        Forward pass through ensemble
        Args:
            x: Input tensor or dict of input tensors for different views
            model_outputs: Pre-computed outputs (for inference efficiency)
        """
        if model_outputs is None:
            outputs = []
            weights = []
            
            for name, model in self.models.items():
                try:
                    if isinstance(x, dict) and name in x:
                        # Use specific input for this model (e.g., different view)
                        model_input = x[name]
                    else:
                        # Use same input for all models
                        model_input = x
                    
                    # Get model output
                    output = model(model_input)
                    outputs.append(output)
                    weights.append(self.ensemble_weights[name])
                except Exception as e:
                    print(f"Error in model {name}: {e}")
                    continue
            
            if not outputs:
                raise RuntimeError("No models produced valid outputs")
        else:
            outputs = model_outputs
            weights = [self.ensemble_weights[name] for name in self.models.keys()]
        
        # Weighted ensemble
        weighted_outputs = []
        total_weight = 0
        
        for output, weight in zip(outputs, weights):
            # Apply temperature scaling
            scaled_output = output / self.temperature
            # Apply softmax to get probabilities
            prob = F.softmax(scaled_output, dim=1)
            # Weight the probabilities
            weighted_prob = prob * torch.abs(weight)  # Use absolute weight
            weighted_outputs.append(weighted_prob)
            total_weight += torch.abs(weight)
        
        # Average weighted probabilities
        ensemble_prob = torch.stack(weighted_outputs).sum(dim=0) / total_weight
        # Convert back to logits for loss calculation
        ensemble_logits = torch.log(ensemble_prob + 1e-8)
        
        return ensemble_logits
    
    def get_individual_outputs(self, x):
        """Get outputs from all individual models"""
        outputs = {}
        for name, model in self.models.items():
            try:
                if isinstance(x, dict) and name in x:
                    model_input = x[name]
                else:
                    model_input = x
                
                with torch.no_grad():
                    output = model(model_input)
                    outputs[name] = F.softmax(output, dim=1)
            except Exception as e:
                print(f"Error in model {name}: {e}")
                continue
        return outputs

class EnsembleTrainer:
    """Trainer class for CNN Ensemble"""
    def __init__(self, ensemble_model, device='cuda'):
        self.ensemble = ensemble_model
        self.device = device
        self.individual_models_trained = False
    
    def train_individual_models(self, train_loaders, val_loaders, num_epochs=100):
        """Train each model individually first"""
        print("Training individual models...")
        
        for model_name, model in self.ensemble.models.items():
            print(f"\nTraining {model_name}...")
            # Get appropriate data loader
            train_loader = train_loaders.get(model_name, train_loaders['default'])
            val_loader = val_loaders.get(model_name, val_loaders['default'])
            
            # Train individual model
            self._train_single_model(
                model, train_loader, val_loader,
                num_epochs, model_name
            )
        
        self.individual_models_trained = True
        print("Individual model training completed!")
    
    def _train_single_model(self, model, train_loader, val_loader, num_epochs, model_name):
        """Train a single model"""
        model = model.to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
        
        best_auc = 0.0
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            # Validation phase
            model.eval()
            val_predictions = []
            val_probabilities = []
            val_labels = []
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = model(images)
                    probs = F.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs.data, 1)
                    
                    val_predictions.extend(predicted.cpu().numpy())
                    val_probabilities.extend(probs[:, 1].cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
            
            # Calculate metrics
            val_auc = roc_auc_score(val_labels, val_probabilities)
            val_acc = accuracy_score(val_labels, val_predictions)
            train_acc = train_correct / train_total
            
            scheduler.step(val_auc)
            
            if epoch % 20 == 0:
                print(f' Epoch {epoch}: Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}, Val AUC: {val_auc:.3f}')
            
            # Save best model
            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(model.state_dict(), f'best_{model_name}.pth')
        
        print(f' Best AUC for {model_name}: {best_auc:.3f}')
    
    def train_ensemble(self, train_loader, val_loader, num_epochs=50):
        """Train the ensemble weights"""
        if not self.individual_models_trained:
            print("Warning: Individual models not trained yet!")
        
        print("Training ensemble weights...")
        
        # Freeze individual model parameters
        for model in self.ensemble.models.values():
            for param in model.parameters():
                param.requires_grad = False
        
        # Only train ensemble weights and temperature
        optimizer = torch.optim.Adam([
            *self.ensemble.ensemble_weights.values(),
            self.ensemble.temperature
        ], lr=0.01)
        
        criterion = nn.CrossEntropyLoss()
        best_ensemble_auc = 0.0
        
        for epoch in range(num_epochs):
            self.ensemble.train()
            train_loss = 0.0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                ensemble_output = self.ensemble(images)
                loss = criterion(ensemble_output, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            self.ensemble.eval()
            val_predictions = []
            val_probabilities = []
            val_labels = []
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    ensemble_output = self.ensemble(images)
                    probs = F.softmax(ensemble_output, dim=1)
                    _, predicted = torch.max(ensemble_output, 1)
                    
                    val_predictions.extend(predicted.cpu().numpy())
                    val_probabilities.extend(probs[:, 1].cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
            
            val_auc = roc_auc_score(val_labels, val_probabilities)
            val_acc = accuracy_score(val_labels, val_predictions)
            
            print(f'Ensemble Epoch {epoch}: Val Acc: {val_acc:.3f}, Val AUC: {val_auc:.3f}')
            
            if val_auc > best_ensemble_auc:
                best_ensemble_auc = val_auc
                torch.save(self.ensemble.state_dict(), 'best_ensemble.pth')
        
        print(f'Best ensemble AUC: {best_ensemble_auc:.3f}')
        
        # Print final weights
        print("\nFinal ensemble weights:")
        for name, weight in self.ensemble.ensemble_weights.items():
            print(f"  {name}: {weight.item():.3f}")
        print(f"  Temperature: {self.ensemble.temperature.item():.3f}")

def create_multi_view_data(images, view_type='axial'):
    """Create different views of the same data"""
    if view_type == 'coronal':
        # Simulate coronal view by rotating/flipping
        return torch.flip(images, dims=[2])
    elif view_type == 'sagittal':
        # Simulate sagittal view
        return torch.flip(images, dims=[3])
    else:
        # Return original axial view
        return images

# Usage example
if __name__ == "__main__":
    # Initialize ensemble
    ensemble = CNNEnsemble(num_classes=2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ensemble = ensemble.to(device)
    
    print(f"CNN Ensemble initialized with {len(ensemble.models)} models")
    print(f"Total parameters: {sum(p.numel() for p in ensemble.parameters())}")
    
    # Initialize trainer
    trainer = EnsembleTrainer(ensemble, device)
    
    # Test forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 224, 224).to(device)
    
    with torch.no_grad():
        output = ensemble(test_input)
        individual_outputs = ensemble.get_individual_outputs(test_input)
    
    print(f"Ensemble output shape: {output.shape}")
    print(f"Individual models: {list(individual_outputs.keys())}")
    print("CNN Ensemble ready for training!")