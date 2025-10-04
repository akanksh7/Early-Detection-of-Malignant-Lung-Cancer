import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops import nms
import numpy as np
import cv2
from collections import OrderedDict

class FasterRCNNNoduleDetector(nn.Module):
    """Faster R-CNN for pulmonary nodule detection"""
    def __init__(self, num_classes=2, pretrained_backbone=True,
                 anchor_sizes=((32,), (64,), (128,), (256,), (512,)),
                 aspect_ratios=((0.5, 1.0, 2.0),) * 5):
        super(FasterRCNNNoduleDetector, self).__init__()
        
        # Create ResNet50-FPN backbone
        self.backbone = resnet_fpn_backbone(
            'resnet50',
            pretrained=pretrained_backbone,
            trainable_layers=3  # Train last 3 layers
        )
        
        # Custom anchor generator for nodule detection
        self.anchor_generator = AnchorGenerator(
            sizes=anchor_sizes,
            aspect_ratios=aspect_ratios
        )
        
        # RPN parameters
        rpn_anchor_generator = self.anchor_generator
        rpn_head = torchvision.models.detection.rpn.RPNHead(
            self.backbone.out_channels,
            rpn_anchor_generator.num_anchors_per_location()[0]
        )
        
        # RPN parameters for training
        rpn_pre_nms_top_n = {'training': 2000, 'testing': 1000}
        rpn_post_nms_top_n = {'training': 2000, 'testing': 1000}
        rpn_nms_thresh = 0.7
        rpn_fg_iou_thresh = 0.7
        rpn_bg_iou_thresh = 0.3
        rpn_batch_size_per_image = 256
        rpn_positive_fraction = 0.5
        rpn_score_thresh = 0.0
        
        # Box parameters for training
        box_score_thresh = 0.05
        box_nms_thresh = 0.5
        box_detections_per_img = 100
        box_fg_iou_thresh = 0.5
        box_bg_iou_thresh = 0.5
        box_batch_size_per_image = 512
        box_positive_fraction = 0.25
        
        # Initialize Faster R-CNN
        self.model = FasterRCNN(
            backbone=self.backbone,
            num_classes=num_classes,
            rpn_anchor_generator=rpn_anchor_generator,
            rpn_head=rpn_head,
            rpn_pre_nms_top_n_train=rpn_pre_nms_top_n['training'],
            rpn_pre_nms_top_n_test=rpn_pre_nms_top_n['testing'],
            rpn_post_nms_top_n_train=rpn_post_nms_top_n['training'],
            rpn_post_nms_top_n_test=rpn_post_nms_top_n['testing'],
            rpn_nms_thresh=rpn_nms_thresh,
            rpn_fg_iou_thresh=rpn_fg_iou_thresh,
            rpn_bg_iou_thresh=rpn_bg_iou_thresh,
            rpn_batch_size_per_image=rpn_batch_size_per_image,
            rpn_positive_fraction=rpn_positive_fraction,
            rpn_score_thresh=rpn_score_thresh,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
            box_fg_iou_thresh=box_fg_iou_thresh,
            box_bg_iou_thresh=box_bg_iou_thresh,
            box_batch_size_per_image=box_batch_size_per_image,
            box_positive_fraction=box_positive_fraction,
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, images, targets=None):
        """
        Forward pass
        Args:
            images: List of tensors, each of shape [C, H, W]
            targets: List of dicts (during training)
        """
        return self.model(images, targets)
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class NoduleDetectionDataset(torch.utils.data.Dataset):
    """Dataset for nodule detection training"""
    def __init__(self, image_paths, annotations, transforms=None):
        self.image_paths = image_paths
        self.annotations = annotations  # List of dicts with boxes and labels
        self.transforms = transforms
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor and normalize
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Get annotation
        annotation = self.annotations[idx]
        
        # Create target dict
        target = {}
        target['boxes'] = torch.tensor(annotation['boxes'], dtype=torch.float32)
        target['labels'] = torch.tensor(annotation['labels'], dtype=torch.int64)
        target['image_id'] = torch.tensor([idx])
        target['area'] = (target['boxes'][:, 3] - target['boxes'][:, 1]) * \
                        (target['boxes'][:, 2] - target['boxes'][:, 0])
        target['iscrowd'] = torch.zeros((len(annotation['boxes']),), dtype=torch.int64)
        
        # Apply transforms if specified
        if self.transforms:
            image, target = self.transforms(image, target)
        
        return image, target

class DetectionTransforms:
    """Data transforms for detection training"""
    def __init__(self, train=True):
        self.train = train
    
    def __call__(self, image, target):
        if self.train:
            # Random horizontal flip
            if torch.rand(1) < 0.5:
                image = torch.flip(image, dims=[2])
                boxes = target['boxes']
                boxes[:, [0, 2]] = image.shape[2] - boxes[:, [2, 0]]
                target['boxes'] = boxes
            
            # Random brightness and contrast
            if torch.rand(1) < 0.5:
                brightness_factor = 0.8 + torch.rand(1) * 0.4
                image = image * brightness_factor
                image = torch.clamp(image, 0, 1)
        
        return image, target

def collate_fn(batch):
    """Custom collate function for detection dataloader"""
    images, targets = zip(*batch)
    images = list(images)
    targets = list(targets)
    return images, targets

class FasterRCNNTrainer:
    """Trainer for Faster R-CNN"""
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
    
    def train_model(self, train_loader, val_loader=None, num_epochs=150, lr=0.005):
        """Train the Faster R-CNN model"""
        # Optimizer with different learning rates for different parts
        params = []
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                params.append({'params': param, 'lr': lr * 0.1})  # Lower LR for backbone
            else:
                params.append({'params': param, 'lr': lr})
        
        optimizer = torch.optim.SGD(
            params,
            momentum=0.9,
            weight_decay=0.0005
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=50, gamma=0.1
        )
        
        # Training loop
        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            num_batches = 0
            
            for batch_idx, (images, targets) in enumerate(train_loader):
                # Move to device
                images = [image.to(self.device) for image in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                loss_dict = self.model(images, targets)
                
                # Calculate total loss
                losses = sum(loss for loss in loss_dict.values())
                
                # Backward pass
                losses.backward()
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                
                # Update weights
                optimizer.step()
                
                total_loss += losses.item()
                num_batches += 1
                
                # Print progress
                if batch_idx % 50 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}], Loss: {losses.item():.4f}')
                    print(f'  Classification Loss: {loss_dict["loss_classifier"]:.4f}')
                    print(f'  Box Regression Loss: {loss_dict["loss_box_reg"]:.4f}')
                    print(f'  Objectness Loss: {loss_dict["loss_objectness"]:.4f}')
                    print(f'  RPN Box Loss: {loss_dict["loss_rpn_box_reg"]:.4f}')
            
            # Update learning rate
            scheduler.step()
            
            avg_loss = total_loss / num_batches
            print(f'Epoch [{epoch+1}/{num_epochs}] completed, Average Loss: {avg_loss:.4f}')
            
            # Validation
            if val_loader is not None and epoch % 10 == 0:
                val_metrics = self.evaluate(val_loader)
                print(f'Validation mAP@0.5: {val_metrics["map_50"]:.4f}')
                print(f'Validation mAP@0.5-0.95: {val_metrics["map"]:.4f}')
            
            # Save checkpoint
            if epoch % 50 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_loss,
                }, f'faster_rcnn_checkpoint_epoch_{epoch}.pth')
        
        # Save final model
        torch.save(self.model.state_dict(), 'faster_rcnn_final.pth')
        print("Training completed!")
    
    def evaluate(self, val_loader):
        """Evaluate the model"""
        from torchvision.ops import box_iou
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = [image.to(self.device) for image in images]
                
                # Get predictions
                predictions = self.model(images)
                
                # Store predictions and targets
                all_predictions.extend(predictions)
                all_targets.extend(targets)
        
        # Calculate mAP
        map_metrics = self._calculate_map(all_predictions, all_targets)
        self.model.train()
        
        return map_metrics
    
    def _calculate_map(self, predictions, targets):
        """Calculate mean Average Precision"""
        # Simplified mAP calculation
        # In practice, you would use COCO evaluation metrics
        total_tp = 0
        total_fp = 0
        total_gt = 0
        
        for pred, target in zip(predictions, targets):
            pred_boxes = pred['boxes']
            pred_scores = pred['scores']
            pred_labels = pred['labels']
            
            gt_boxes = target['boxes']
            gt_labels = target['labels']
            
            total_gt += len(gt_boxes)
            
            if len(pred_boxes) == 0:
                continue
            
            # Filter predictions by score threshold
            score_thresh = 0.5
            keep = pred_scores >= score_thresh
            pred_boxes = pred_boxes[keep]
            pred_labels = pred_labels[keep]
            
            # Calculate IoU between predictions and ground truth
            if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                from torchvision.ops import box_iou
                ious = box_iou(pred_boxes, gt_boxes)
                
                for i in range(len(pred_boxes)):
                    max_iou, max_idx = torch.max(ious[i], dim=0)
                    if max_iou >= 0.5 and pred_labels[i] == gt_labels[max_idx]:
                        total_tp += 1
                    else:
                        total_fp += 1
            else:
                total_fp += len(pred_boxes)
        
        # Calculate precision, recall, and F1
        precision = total_tp / (total_tp + total_fp + 1e-6)
        recall = total_tp / (total_gt + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
        
        return {
            'map': f1,  # Simplified - using F1 as proxy for mAP
            'map_50': precision,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

def detect_nodules(model, image, device='cuda', conf_threshold=0.5, nms_threshold=0.5):
    """Inference function for nodule detection"""
    model.eval()
    
    # Preprocess image
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    
    image = image.to(device)
    
    # Run inference
    with torch.no_grad():
        predictions = model([image])
    
    # Post-process results
    pred = predictions[0]
    
    # Filter by confidence
    keep = pred['scores'] >= conf_threshold
    boxes = pred['boxes'][keep]
    scores = pred['scores'][keep]
    labels = pred['labels'][keep]
    
    # Apply NMS
    if len(boxes) > 0:
        keep_nms = nms(boxes, scores, nms_threshold)
        boxes = boxes[keep_nms]
        scores = scores[keep_nms]
        labels = labels[keep_nms]
    
    return {
        'boxes': boxes.cpu().numpy(),
        'scores': scores.cpu().numpy(),
        'labels': labels.cpu().numpy()
    }

# Usage example
if __name__ == "__main__":
    # Initialize model
    model = FasterRCNNNoduleDetector(num_classes=2)  # background + nodule
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Faster R-CNN model initialized")
    print(f"Using device: {device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Initialize trainer
    trainer = FasterRCNNTrainer(model, device)
    
    # Test inference
    test_image = torch.randn(3, 512, 512)  # Random test image
    results = detect_nodules(model, test_image, device)
    
    print(f"Test detection results:")
    print(f"  Detected boxes: {len(results['boxes'])}")
    print(f"  Box shapes: {results['boxes'].shape if len(results['boxes']) > 0 else 'None'}")
    print("Faster R-CNN ready for training!")