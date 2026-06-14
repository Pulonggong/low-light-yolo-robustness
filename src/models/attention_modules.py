# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

# ultralytics/nn/modules/attn_extra.py
import torch, torch.nn as nn
import torch.nn.functional as F

class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4): super().__init__(); self.e=e_lambda
    def forward(self, x):
        m = x.mean(dim=(2,3), keepdim=True)
        v = ((x-m)**2).mean(dim=(2,3), keepdim=True)
        a = (x-m) / torch.sqrt(v + self.e)
        return x * torch.sigmoid(a)

class CoordAtt(nn.Module):
    def __init__(self, c, reduction=32):
        super().__init__(); m=max(8, c//reduction)
        self.ph = nn.AdaptiveAvgPool2d((None,1))
        self.pw = nn.AdaptiveAvgPool2d((1,None))
        self.conv1 = nn.Conv2d(c, m, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(m); self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(m, c, 1, bias=False)
        self.conv_w = nn.Conv2d(m, c, 1, bias=False)
    def forward(self, x):
        b,c,h,w = x.size()
        x_h = self.ph(x)                # [B,C,H,1]
        x_w = self.pw(x).permute(0,1,3,2)  # [B,C,1,W]→[B,C,W,1]
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0,1,3,2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return x * a_h * a_w

class SimSPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__(); c_=c1//2
        self.cv1 = nn.Conv2d(c1, c_, 1, 1)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k//2)
        self.cv2 = nn.Conv2d(c_*4, c2, 1, 1); self.act=nn.SiLU(inplace=True)
    def forward(self, x):
        x = self.act(self.cv1(x))
        y1 = self.pool(x); y2 = self.pool(y1); y3 = self.pool(y2)
        y = torch.cat([x, y1, y2, y3], 1)
        return self.act(self.cv2(y))
