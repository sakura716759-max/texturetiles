"""固定 ImageNet VGG16 前四个卷积块，逐样本匹配多层 Gram 统计。"""
import torch
from torch import nn
from torchvision.models import VGG16_Weights
from torchvision.models.vgg import make_layers, cfgs


def gram(features):
    """将每张图的空间维度展平，按位置数归一化通道内积，得到各通道共同响应的强度。"""
    f = features.flatten(2)
    return f @ f.transpose(1, 2) / f.size(2)


class TextureLoss(nn.Module):
    layers = (1, 3, 6, 8, 11, 15, 18)

    def __init__(self, reference):
        """冻结预训练 VGG16 的特征层，缓存参考图的多层 Gram 矩阵和颜色统计量。"""
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)
        net = make_layers(cfgs["D"])[:self.layers[-1] + 1]
        net.load_state_dict({key: weights["features." + key] for key in net.state_dict()})
        self.features = net.to(reference.device).eval().requires_grad_(False)
        norm = VGG16_Weights.IMAGENET1K_V1.transforms()
        self.mean = reference.new_tensor(norm.mean).view(1, 3, 1, 1)
        self.std = reference.new_tensor(norm.std).view(1, 3, 1, 1)
        self.target = list(self.describe(reference))
        self.stats = self.moments(reference)

    def describe(self, image):
        """按 ImageNet 参数标准化图像，依次产出指定特征层的 Gram 矩阵。"""
        x = (image - self.mean) / self.std
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.layers:
                yield gram(x)

    @staticmethod
    def moments(image):
        """在每张图内按通道计算标准差和均值，用于约束生成图的对比度与色调。"""
        return torch.cat(torch.std_mean(image, dim=(2, 3), unbiased=False), dim=1)

    def forward(self, image):
        """将各层相对 Gram 误差取平均，再加上十倍颜色误差，分别返回总损失和纹理损失。"""
        # 以目标特征的均方值为分母，避免某一层仅因数值较大就主导训练。
        distances = [(g - target).square().mean() / target.square().mean().clamp_min(1e-8)
                     for g, target in zip(self.describe(image), self.target, strict=True)]
        style = torch.stack(distances).mean()
        color = (self.moments(image) - self.stats).square().mean()
        return style + 10 * color, style
