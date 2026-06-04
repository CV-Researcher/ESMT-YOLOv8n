import torch
import torch.nn as nn

class Enhanced_SimAM(nn.Module):
    def __init__(self, channels, reduction=16, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon
        
        # Spatial Attention Branch
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        # Channel Attention Branch
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # Learnable fusion weights for attention mechanisms
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.25))
        self.gamma = nn.Parameter(torch.tensor(0.25))

    def forward(self, x):
        # 1. Energy-based Attention (SimAM baseline)
        mean = x.mean(dim=[2, 3], keepdim=True)
        var = ((x - mean) ** 2).mean(dim=[2, 3], keepdim=True)
        energy = var / (var + self.epsilon)

        # 2. Channel Attention Extraction
        ca = self.channel_attention(x)

        # 3. Spatial Attention Extraction
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        sa_input = torch.cat([avg_pool, max_pool], dim=1)
        sa = self.spatial_attention(sa_input)

        # 4. Synergistic Fusion of Attention Weights
        out = x * (self.alpha * torch.sigmoid(energy) + self.beta * ca + self.gamma * sa)
        return out

class ES_SPPCSPC(nn.Module):
    def __init__(self, c_in, c_out, groups=4):
        super().__init__()
        c_hidden = int(2 * c_out * 0.5)

        # Group Convolution Layers
        self.gconv1 = nn.Conv2d(c_in, c_hidden, kernel_size=1, stride=1, groups=groups)
        self.gconv2 = nn.Conv2d(c_hidden, c_hidden, kernel_size=3, padding=1, groups=groups)
        self.gconv3 = nn.Conv2d(c_in, c_hidden, kernel_size=3, padding=1, groups=groups)
        self.gconv4 = nn.Conv2d(3 * c_hidden, c_hidden, kernel_size=1, stride=1, groups=groups)
        
        # Depthwise Convolution and Channel Shuffle
        self.dwconv = nn.Conv2d(c_hidden, c_hidden, kernel_size=3, padding=1, groups=c_hidden)
        self.channel_shuffle = ChannelShuffle(groups=groups)

        # Parallel Max Pooling Operations
        self.max_pools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2) for k in (5, 9, 13)
        ])

        # Enhanced SimAM Module
        self.simam = Enhanced_SimAM(channels = 3 * c_hidden)

    def forward(self, x):
        # --- Stage 1: Initial Grouped Projections ---
        x1 = self.gconv1(x)
        x3 = self.gconv1(x) 

        # --- Stage 2: Depthwise Extraction & Channel Reordering ---
        x1 = self.dwconv(x1)
        x1 = self.channel_shuffle(x1)
        x1 = torch.add(x1, x) # Residual connection

        x1 = self.gconv2(x1)
        x4 = self.gconv3(x)

        # --- Stage 3: Spatial Pyramid Pooling ---
        pooled = torch.cat([m(x1) for m in self.max_pools], dim=1)

        # --- Stage 4: Feature Compression & Cross-Stage Concatenation ---
        x2 = self.gconv4(pooled)
        x2 = self.gconv2(x2)
        x2 = torch.cat([x2, x4, x3], dim=1)

        # --- Stage 5: Enhanced Attention Calibration ---
        y = self.simam(x2)

        # --- Stage 6: Final Output Projection ---
        output = self.gconv4(y)

        return output
