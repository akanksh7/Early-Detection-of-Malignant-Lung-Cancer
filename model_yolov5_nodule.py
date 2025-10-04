import torch
import torch.nn as nn
import torchvision
import cv2
import numpy as np
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import math

class Focus(nn.Module):
    """Focus wh information into c-space"""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super(Focus, self).__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act)
    
    def forward(self, x):
        return self.conv(torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2],
                                    x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1))

class Conv(nn.Module):
    """Standard convolution"""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

def autopad(k, p):
    """Pad to 'same'"""
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class Bottleneck(nn.Module):
    """Standard bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super(Bottleneck, self).__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2
    
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super(C3, self).__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])
    
    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))

class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast"""
    def __init__(self, c1, c2, k=5):
        super(SPPF, self).__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
    
    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat([x, y1, y2, self.m(y2)], 1))

class Detect(nn.Module):
    """YOLOv5 Detect head for detection model"""
    def __init__(self, nc=1, anchors=(), ch=()):
        super(Detect, self).__init__()
        self.nc = nc  # number of classes
        self.no = nc + 5  # number of outputs per anchor
        self.nl = len(anchors)  # number of detection layers
        self.na = len(anchors[0]) // 2  # number of anchors
        self.grid = [torch.zeros(1)] * self.nl
        self.anchor_grid = [torch.zeros(1)] * self.nl
        self.register_buffer('anchors', torch.tensor(anchors).float().view(self.nl, -1, 2))
        self.m = nn.ModuleList(nn.Conv2d(x, self.no * self.na, 1) for x in ch)
        self.inplace = True
        self.onnx_dynamic = False
        self.stride = None
    
    def forward(self, x):
        z = []
        for i in range(self.nl):
            x[i] = self.m[i](x[i])
            bs, _, ny, nx = x[i].shape
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            
            if not self.training:
                if self.grid[i].shape[2:4] != x[i].shape[2:4] or self.onnx_dynamic:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)
                
                y = x[i].sigmoid()
                if self.inplace:
                    y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]
                    y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
                else:
                    xy = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]
                    wh = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
                    y = torch.cat((xy, wh, y[..., 4:]), -1)
                z.append(y.view(bs, -1, self.no))
        
        return x if self.training else (torch.cat(z, 1), x)
    
    def _make_grid(self, nx=20, ny=20, i=0):
        d = self.anchors[i].device
        yv, xv = torch.meshgrid([torch.arange(ny).to(d), torch.arange(nx).to(d)])
        grid = torch.stack((xv, yv), 2).expand((1, self.na, ny, nx, 2)).float()
        anchor_grid = (self.anchors[i].clone() * self.stride[i]).view((1, self.na, 1, 1, 2)).expand((1, self.na, ny, nx, 2)).float()
        return grid, anchor_grid

class YOLOv5(nn.Module):
    """YOLOv5 model for pulmonary nodule detection"""
    def __init__(self, cfg='yolov5s.yaml', ch=3, nc=1, anchors=None):
        super(YOLOv5, self).__init__()
        # Define anchors for nodule detection (optimized for medical imaging)
        self.anchors = anchors or [
            [10, 13, 16, 30, 33, 23],  # P3/8
            [30, 61, 62, 45, 59, 119],  # P4/16
            [116, 90, 156, 198, 373, 326]  # P5/32
        ]
        
        # Backbone (CSPDarknet)
        self.backbone = nn.Sequential(
            Focus(ch, 64, 3),  # 0-P1/2
            Conv(64, 128, 3, 2),  # 1-P2/4
            C3(128, 128, 3),  # 2
            Conv(128, 256, 3, 2),  # 3-P3/8
            C3(256, 256, 6),  # 4
            Conv(256, 512, 3, 2),  # 5-P4/16
            C3(512, 512, 9),  # 6
            Conv(512, 1024, 3, 2),  # 7-P5/32
            C3(1024, 1024, 3),  # 8
            SPPF(1024, 1024, 5),  # 9
        )
        
        # Neck (PANet)
        self.neck = nn.Sequential(
            Conv(1024, 512, 1, 1),  # 10
            nn.Upsample(None, 2, 'nearest'),  # 11
            C3(1024, 512, 3, False),  # 12 (P4/16-medium)
            Conv(512, 256, 1, 1),  # 13
            nn.Upsample(None, 2, 'nearest'),  # 14
            C3(512, 256, 3, False),  # 15 (P3/8-small)
            Conv(256, 256, 3, 2),  # 16
            C3(512, 512, 3, False),  # 17 (P4/16-medium)
            Conv(512, 512, 3, 2),  # 18
            C3(1024, 1024, 3, False),  # 19 (P5/32-large)
        )
        
        # Detection head
        self.detect = Detect(nc, self.anchors, [256, 512, 1024])
        self.detect.stride = torch.tensor([8., 16., 32.])
        self.detect.anchors /= self.detect.stride.view(-1, 1, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x):
        # Backbone forward pass
        y = []
        for m in self.backbone:
            x = m(x)
            if isinstance(m, (C3, SPPF)) and len(y) < 3:
                y.append(x)
        
        # Neck forward pass
        x = self.neck[0](x)  # Conv
        x = self.neck[1](x)  # Upsample
        x = torch.cat([x, y[1]], 1)  # Concat P4
        x = self.neck[2](x)  # C3
        x2 = self.neck[3](x)  # Conv
        x2 = self.neck[4](x2)  # Upsample
        x2 = torch.cat([x2, y[0]], 1)  # Concat P3
        x2 = self.neck[5](x2)  # C3 (P3/8-small)
        
        x3 = self.neck[6](x2)  # Conv
        x3 = torch.cat([x3, x], 1)  # Concat
        x3 = self.neck[7](x3)  # C3 (P4/16-medium)
        
        x4 = self.neck[8](x3)  # Conv
        x4 = torch.cat([x4, y[2]], 1)  # Concat
        x4 = self.neck[9](x4)  # C3 (P5/32-large)
        
        # Detection
        return self.detect([x2, x3, x4])
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

# Loss function for YOLOv5
class YOLOv5Loss(nn.Module):
    """YOLOv5 loss function"""
    def __init__(self, model):
        super(YOLOv5Loss, self).__init__()
        device = next(model.parameters()).device
        self.device = device
        
        # Loss weights
        self.hyp = {
            'box': 0.05,
            'cls': 0.3,
            'obj': 0.7,
            'anchor_t': 4.0,
        }
        
        self.na = model.detect.na
        self.nc = model.detect.nc
        self.nl = model.detect.nl
        self.anchors = model.detect.anchors
        self.device = device
        
        # Define criteria
        self.BCEcls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
        self.BCEobj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
        
        # Focal loss parameters
        self.cp, self.cn = 1.0, 0.0
        self.fp = 1.0
        self.fn = 0.0
        self.alpha = 1.0
        self.gamma = 1.5
    
    def forward(self, p, targets):
        """
        Args:
            p: model predictions [batch_size, num_anchors, grid_h, grid_w, num_classes + 5]
            targets: ground truth [num_targets, 6] (image_id, class_id, x, y, w, h)
        """
        lcls = torch.zeros(1, device=self.device)
        lbox = torch.zeros(1, device=self.device)
        lobj = torch.zeros(1, device=self.device)
        
        tcls, tbox, indices, anchors = self.build_targets(p, targets)
        
        # Calculate losses for each detection layer
        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]
            tobj = torch.zeros_like(pi[..., 0], device=self.device)
            
            n = b.shape[0]
            if n:
                ps = pi[b, a, gj, gi]
                
                # Regression
                pxy = ps[:, :2].sigmoid() * 2. - 0.5
                pwh = (ps[:, 2:4].sigmoid() * 2) ** 2 * anchors[i]
                pbox = torch.cat((pxy, pwh), 1)
                iou = bbox_iou(pbox.T, tbox[i], x1y1x2y2=False, CIoU=True)
                lbox += (1.0 - iou).mean()
                
                # Objectness
                tobj[b, a, gj, gi] = (1.0 - 0.5) + 0.5 * iou.detach().clamp(0).type(tobj.dtype)
                
                # Classification
                if self.nc > 1:
                    t = torch.full_like(ps[:, 5:], self.cn, device=self.device)
                    t[range(n), tcls[i]] = self.cp
                    lcls += self.BCEcls(ps[:, 5:], t)
            
            lobj += self.BCEobj(pi[..., 4], tobj) * (1.4 if i == 0 else 1.0)
        
        lbox *= self.hyp['box']
        lobj *= self.hyp['obj']
        lcls *= self.hyp['cls']
        bs = tobj.shape[0]
        loss = lbox + lobj + lcls
        return loss * bs, torch.cat((lbox, lobj, lcls, loss)).detach()
    
    def build_targets(self, p, targets):
        """Build targets for compute_loss()"""
        na, nt = self.na, targets.shape[0]
        tcls, tbox, indices, anch = [], [], [], []
        gain = torch.ones(7, device=targets.device)
        ai = torch.arange(na, device=targets.device).float().view(na, 1).repeat(1, nt)
        targets = torch.cat((targets.repeat(na, 1, 1), ai[:, :, None]), 2)
        
        g = 0.5
        off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=targets.device).float() * g
        
        for i in range(self.nl):
            anchors = self.anchors[i]
            gain[2:6] = torch.tensor(p[i].shape)[[3, 2, 3, 2]]
            t = targets * gain
            
            if nt:
                r = t[:, :, 4:6] / anchors[:, None]
                j = torch.max(r, 1. / r).max(2)[0] < self.hyp['anchor_t']
                t = t[j]
                
                gxy = t[:, 2:4]
                gxi = gain[[2, 3]] - gxy
                j, k = ((gxy % 1. < g) & (gxy > 1.)).T
                l, m = ((gxi % 1. < g) & (gxi > 1.)).T
                j = torch.stack((torch.ones_like(j), j, k, l, m))
                t = t.repeat((5, 1, 1))[j]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                offsets = 0
            
            b, c = t[:, :2].long().T
            gxy = t[:, 2:4]
            gwh = t[:, 4:6]
            gij = (gxy - offsets).long()
            gi, gj = gij.T
            a = t[:, 6].long()
            
            indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))
            tbox.append(torch.cat((gxy - gij, gwh), 1))
            anch.append(anchors[a])
            tcls.append(c)
        
        return tcls, tbox, indices, anch

def bbox_iou(box1, box2, x1y1x2y2=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    """Calculate IoU between boxes"""
    if x1y1x2y2:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[0], box1[1], box1[2], box1[3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[0], box2[1], box2[2], box2[3]
    else:
        b1_x1, b1_x2 = box1[0] - box1[2] / 2, box1[0] + box1[2] / 2
        b1_y1, b1_y2 = box1[1] - box1[3] / 2, box1[1] + box1[3] / 2
        b2_x1, b2_x2 = box2[0] - box2[2] / 2, box2[0] + box2[2] / 2
        b2_y1, b2_y2 = box2[1] - box2[3] / 2, box2[1] + box2[3] / 2
    
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    
    iou = inter / union
    
    if CIoU or DIoU or GIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        
        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                    (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
            
            if DIoU:
                return iou - rho2 / c2
            elif CIoU:
                v = (4 / math.pi ** 2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
        else:
            c_area = cw * ch + eps
            return iou - (c_area - union) / c_area
    else:
        return iou

# Training function
def train_yolov5(model, train_loader, val_loader, num_epochs=300, device='cuda'):
    """Training function for YOLOv5"""
    criterion = YOLOv5Loss(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.937, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_map = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            predictions = model(images)
            loss, loss_items = criterion(predictions, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        scheduler.step()
        
        # Validation
        if epoch % 10 == 0:
            model.eval()
            # Add validation logic here
            print(f'Epoch {epoch+1} completed, Average Loss: {total_loss/len(train_loader):.4f}')
    
    return model

# Usage example
if __name__ == "__main__":
    # Initialize model
    model = YOLOv5(nc=1)  # 1 class for nodule detection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"YOLOv5 model initialized with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test forward pass
    x = torch.randn(1, 3, 640, 640).to(device)
    with torch.no_grad():
        output = model(x)
    print(f"Output shape: {[o.shape for o in output] if isinstance(output, (list, tuple)) else output.shape}")