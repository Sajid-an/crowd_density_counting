import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

class BaseConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, activation=None, use_bn=False):
        super(BaseConv, self).__init__()
        self.use_bn = use_bn
        self.activation = activation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x

class VGGSmall(nn.Module):
    def __init__(self):
        super(VGGSmall, self).__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1_1 = BaseConv(3, 32, 3, activation=nn.ReLU(), use_bn=True)
        self.conv1_2 = BaseConv(32, 32, 3, activation=nn.ReLU(), use_bn=True)
        self.conv2_1 = BaseConv(32, 64, 3, activation=nn.ReLU(), use_bn=True)
        self.conv2_2 = BaseConv(64, 64, 3, activation=nn.ReLU(), use_bn=True)
        self.conv3_1 = BaseConv(64, 128, 3, activation=nn.ReLU(), use_bn=True)
        self.conv3_2 = BaseConv(128, 128, 3, activation=nn.ReLU(), use_bn=True)
        self.conv4_1 = BaseConv(128, 256, 3, activation=nn.ReLU(), use_bn=True)
        self.conv4_2 = BaseConv(256, 256, 3, activation=nn.ReLU(), use_bn=True)

    def forward(self, x):
        x = self.conv1_1(x)
        x = self.conv1_2(x)
        x = self.pool(x)
        x = self.conv2_1(x)
        conv2_2 = self.conv2_2(x)
        x = self.pool(conv2_2)
        x = self.conv3_1(x)
        conv3_2 = self.conv3_2(x)
        x = self.pool(conv3_2)
        x = self.conv4_1(x)
        conv4_2 = self.conv4_2(x)
        return conv2_2, conv3_2, conv4_2

class BackEndSmall(nn.Module):
    def __init__(self):
        super(BackEndSmall, self).__init__()
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv1 = BaseConv(384, 128, 1, activation=nn.ReLU(), use_bn=True)
        self.conv2 = BaseConv(128, 128, 3, activation=nn.ReLU(), use_bn=True)
        self.conv3 = BaseConv(192, 64, 1, activation=nn.ReLU(), use_bn=True)
        self.conv4 = BaseConv(64, 64, 3, activation=nn.ReLU(), use_bn=True)
        self.conv5 = BaseConv(64, 32, 1, activation=nn.ReLU(), use_bn=True)
        self.conv6 = BaseConv(32, 32, 3, activation=nn.ReLU(), use_bn=True)

    def forward(self, *feats):
        conv2_2, conv3_2, conv4_2 = feats
        x = self.upsample(conv4_2)
        x = torch.cat([x, conv3_2], 1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.upsample(x)
        x = torch.cat([x, conv2_2], 1)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.upsample(x)
        x = self.conv5(x)
        x = self.conv6(x)
        return x

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.vgg = VGGSmall()
        self.amp = BackEndSmall()
        self.dmp = BackEndSmall()
        self.conv_att = BaseConv(32, 1, 1, 1, activation=nn.Sigmoid(), use_bn=True)
        self.conv_out = BaseConv(32, 1, 1, 1, activation=None, use_bn=False)
        self.scale_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, 64),
            nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x, is_training=False):
        feats = self.vgg(x)
        amp_out = self.amp(*feats)
        dmp_out = self.dmp(*feats)
        amp_out = self.conv_att(amp_out)
        dmp_out = amp_out * dmp_out
        dmp_out = self.conv_out(dmp_out)
        scale_weight = self.scale_selector(feats[2])
        return dmp_out, amp_out, scale_weight

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = Model().to(device)
    checkpoint_path = hf_hub_download(
        repo_id="sanji02/crowd_density_vggSmall",
        filename="checkpoint_best.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print("Model loaded successfully")
    return model