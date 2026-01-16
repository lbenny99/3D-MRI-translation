from layers import *

class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, trilinear = False):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.inc = (DoubleConv3d(in_channels, 32))
        self.down1 = (Down3d(32, 64))
        self.down2 = (Down3d(64, 128))
        self.down3 = (Down3d(128, 256))
        factor = 2 if trilinear else 1
        self.down4 = (Down3d(256, 512//factor))
        self.up1 = (Up3d(512, 256 // factor, trilinear))
        self.up2 = (Up3d(256, 128 // factor, trilinear))
        self.up3 = (Up3d(128, 64 // factor, trilinear))
        self.up4 = (Up3d(64, 32, trilinear))
        self.outc = (OutConv(32, out_channels))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
    
class ConditionalDiscriminator(nn.Module):
    def __init__(self, in_channels=3):
        super(ConditionalDiscriminator, self).__init__()
        # in_channels = 1 (T2w) + 2 (FLAIR + T1w) = 3 for the initial layer

        def discriminator_block(in_filters, out_filters, normalization=True):
            """Returns layers of each discriminator block"""
            layers = [nn.Conv3d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.BatchNorm3d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(in_channels, 64, normalization=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.Conv3d(512, 1, 4, padding=0),
            nn.Sigmoid()  # Binary classification (real or fake)
        )

    def forward(self, img):
        return self.model(img)
    

class VoxelwiseViT(nn.Module):
    def __init__(self, features, n_heads, n_blocks, ffn_features, embed_features, volume_shape, rezero=True):
        super().__init__()

        self.volume_shape = volume_shape  # Should be a tuple (C, D, H, W)

        self.trans_input = ViTInput3D(
            input_features=volume_shape[0],
            embed_features=embed_features,
            features=features,
            depth=volume_shape[1],
            height=volume_shape[2],
            width=volume_shape[3]
        )

        self.encoder = TransformerEncoder(
            features, n_heads, n_blocks, ffn_features
        )

        self.trans_output = nn.Linear(features, volume_shape[0])

    def forward(self, x):
        # x : (N, C, D, H, W)

        # itokens : (N, C, D * H * W)
        #        -> (N, D * H * W, C)
        itokens = x.view(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        # y : (N, L, features)
        y = self.trans_input(itokens)
        y = self.encoder(y)

        # otokens : (N, L, C)
        #        -> (N, C, L)
        #         = (N, C, D * H * W)
        otokens = self.trans_output(y).permute(0, 2, 1)

        # Reshape back to (N, C, D, H, W)
        result = otokens.view(x.shape[0], self.volume_shape[0], self.volume_shape[1], self.volume_shape[2], self.volume_shape[3])

        return result
    
class ViTUNet3D(nn.Module):

    def __init__(self, in_channels, out_channels, trilinear=False, trans_features=384, embed_features = 384, num_trans_layers=12, trans_heads=8, ffn_features = 384*4, trans_dropout=0.1):
        super(ViTUNet3D, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.inc = (DoubleConv3d(in_channels, 32))
        self.down1 = (Down3d(32, 64))
        self.down2 = (Down3d(64, 128))
        self.down3 = (Down3d(128, 256))
        factor = 2 if trilinear else 1
        bottle_shape = (512, 2 * factor, 2 * factor, 2 * factor)
        self.down4 = (Down3d(256, 512//factor))

        self.ViTEncoder = VoxelwiseViT(features = trans_features,
                                       n_heads = trans_heads,
                                       n_blocks = num_trans_layers,
                                       ffn_features = ffn_features,
                                       embed_features = embed_features,
                                       volume_shape = bottle_shape
                                       )

        self.up1 = (Up3d(512, 256 // factor, trilinear))
        self.up2 = (Up3d(256, 128 // factor, trilinear))
        self.up3 = (Up3d(128, 64 // factor, trilinear))
        self.up4 = (Up3d(64, 32, trilinear))
        self.outc = (OutConv(32, out_channels))


    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x_trans = self.ViTEncoder(x5)
        x = self.up1(x_trans, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
    
class CustomGenerator(nn.Module):
    def __init__(self, opts):
        super().__init__()

def get_generator(opts):
    try:
        in_channels = opts['in_channels']
        out_channels = opts['out_channels']
        model_name = opts['model_name']
        if opts['build_generator']:
            model = CustomGenerator(opts)
        elif model_name.lower() == 'unet':
            model = UNet(in_channels, out_channels)
        elif model_name.lower() == "ViTUNet3D":
            model = ViTUNet3D(in_channels, out_channels)
        elif model_name.lower() == 'convit':
            pass
        elif model_name.lower() == 'siren':
            pass
        else:
            raise ValueError(f'Unknown model: {model_name}')
        return model
    except KeyError as e:
        raise AssertionError(f'Invalid generator options: {e}')
    
def get_discriminator(opts):
    try:
        in_channels = opts['in_channels']
        model_name = opts['model_name']
        if model_name == 'cd':
            model = ConditionalDiscriminator(in_channels)
    except KeyError:
        model_name = opts['model_name']
        if model_name == 'cd':
            model = ConditionalDiscriminator()
        #elif model_name == '____':
            #pass
        ##.........     
    return model

