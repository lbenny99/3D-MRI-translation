import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv3d(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv3d = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv3d(x)


class Down3d(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, kernel_size = (3, 3, 3)):
        super().__init__()
        self.maxpool_conv3d = nn.Sequential(
            nn.MaxPool3d(kernel_size),
            DoubleConv3d(in_channels, out_channels)
        )

    def forward(self,x):
        return self.maxpool_conv3d(x)


class Up3d(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, trilinear = False):

        super().__init__()
        #if trilinear, use the normal convolutions to reduce the number of channels
        if trilinear:
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
            self.conv = DoubleConv3d(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose3d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv3d(in_channels, out_channels)

    def forward(self, x1, x2, feed_forward = True):
        x1 = self.up(x1)
        # input is CHW
        if feed_forward:
            diffZ = torch.tensor([x2.size()[2] - x1.size()[2]])
            diffY = torch.tensor([x2.size()[3] - x1.size()[3]])
            diffX = torch.tensor([x2.size()[4] - x1.size()[4]])

            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2,
                            diffZ // 2, diffZ - diffZ // 2])
            x = torch.cat([x2, x1], dim=1)
            
        else:
            x = x1

        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layers(x)
    
class FourierEmbedding3D(nn.Module):
    # arXiv: 2011.13775, adjusted to 3D space, include depth embedding

    def __init__(self, features, depth, height, width, **kwargs):
        super().__init__(**kwargs)
        self.projector = nn.Linear(3, features)
        self._depth = depth
        self._height = height
        self._width = width

    def forward(self, z, y, x):
        z_norm = 2 * z / (self._depth - 1) - 1
        y_norm = 2 * y / (self._height - 1) - 1
        x_norm = 2 * x / (self._width - 1) - 1

        # z : (N, L, 3)
        z = torch.cat((z_norm.unsqueeze(2), y_norm.unsqueeze(2), x_norm.unsqueeze(2)), dim=2)

        return torch.sin(self.projector(z))

class ViTInput3D(nn.Module): #Modeified for 3D: Include depth imbeddings

    def __init__(self, input_features, embed_features, features, depth, height, width):

        super().__init__()

        # Generate 3D grid positions for depth, height, and width
        z = torch.arange(depth).to(torch.float32)
        y = torch.arange(height).to(torch.float32)
        x = torch.arange(width).to(torch.float32)

        z, y, x = torch.meshgrid(z, y, x, indexing='ij')

        self.z = z.reshape((1, -1))
        self.y = y.reshape((1, -1))
        self.x = x.reshape((1, -1))

        self.register_buffer('z_const', self.z)
        self.register_buffer('y_const', self.y)
        self.register_buffer('x_const', self.x)

        self.embed = FourierEmbedding3D(embed_features, depth, height, width)
        self.output = nn.Linear(embed_features + input_features, features)

    def forward(self, x):

        # x : (N, C, D*H*W)
        embed = self.embed(self.z_const, self.y_const, self.x_const)

        # embed : (1, D*H*W, embed_features)
        embed = embed.expand((x.shape[0], *embed.shape[1:]))

        # result : (N, D*H*W, embed_features + input_features)
        result = torch.cat([embed, x], dim=2)

        # (N, D*H*W, features)
        return self.output(result)


class TransformerBlock(nn.Module): #Unchanged for 2D vs 3D

    def __init__(self, features, n_heads, ffn_features, dropout=0.1, rezero=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(features)
        self.attn = nn.MultiheadAttention(features, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(features)
        self.mlp = nn.Sequential(
            nn.Linear(features, ffn_features),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_features, features),
            nn.Dropout(dropout)
        )

        self.rezero = rezero
        if rezero:
            self.re_alpha = nn.Parameter(torch.zeros((1,)))
        else:
            self.re_alpha = 1

    def forward(self, x):
        x = self.norm1(x)
        attn_output, _ = self.attn(x, x, x)
        x = x + self.re_alpha * attn_output
        x_norm = self.norm2(x)
        x = x + self.re_alpha * self.mlp(x_norm)
        return x

class TransformerEncoder(nn.Module): #Unchanged for 2D vs 3D

    def __init__(self, features, n_heads, n_blocks, ffn_features,
                 dropout=0.1,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        super().__init__()
        self.device = device

        #Create n encoder blocks
        self.encoder = nn.Sequential(*[
            TransformerBlock(features, n_heads, ffn_features, dropout)
            for _ in range(n_blocks)
        ])

        #Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = x.permute(1, 0, 2)  # Permute to (L, N, E)
        y = self.dropout(y)
        y = self.encoder(x)
        return y.permute((1, 0, 2))  # Permute back to (N, L, E)