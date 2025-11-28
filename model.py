from __future__ import print_function, division
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import torch
from torchvision.models import resnet50


class conv_block(nn.Module):
    """
    Convolution Block 
    """
    def __init__(self, in_ch, out_ch):
        super(conv_block, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )

    def forward(self, x):

        x = self.conv(x)
        return x

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class up_conv(nn.Module):
    """
    Up Convolution Block
    """
    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


class U_Net(nn.Module):
    """
    UNet - Basic Implementation
    Paper : https://arxiv.org/abs/1505.04597
    """
    def __init__(self, in_ch=3, out_ch=1, num_classes_classification=4):
        super(U_Net, self).__init__()

        n1 = 64
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]
        
        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(in_ch, filters[0])
        self.Conv2 = conv_block(filters[0], filters[1])
        self.Conv3 = conv_block(filters[1], filters[2])
        self.Conv4 = conv_block(filters[2], filters[3])
        self.Conv5 = conv_block(filters[3], filters[4])

        self.Up5 = up_conv(filters[4], filters[3])
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Up_conv2 = conv_block(filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], out_ch, kernel_size=1, stride=1, padding=0)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classification_head = nn.Linear(1024, num_classes_classification)

    def forward(self, x):
        print(x.shape)
        e1 = self.Conv1(x)
        print(e1.shape)
        e2 = self.Maxpool1(e1)
        e2 = self.Conv2(e2)
        print(e2.shape)

        e3 = self.Maxpool2(e2)
        e3 = self.Conv3(e3)
        print(e3.shape)

        e4 = self.Maxpool3(e3)
        e4 = self.Conv4(e4)
        print(e4.shape)

        e5 = self.Maxpool4(e4)
        e5 = self.Conv5(e5)
        print(e5.shape)

        global_features = self.global_pool(e5)
        global_features = torch.flatten(global_features, 1)
        classification_output = self.classification_head(global_features)

        d5 = self.Up5(e5)
        d5 = torch.cat((e4, d5), dim=1)

        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((e3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        out = self.Conv(d2)

        #d1 = self.active(out)

        return out, classification_output


class ResU_Net(nn.Module):
    """
    UNet - Basic Implementation
    Paper : https://arxiv.org/abs/1505.04597
    """
    def __init__(self, in_ch=3, out_ch=1, num_classes_classification=4):
        super(ResU_Net, self).__init__()

        n1 = 64
        self.in_planes = 64
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]
        
        # self.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # self.bn1 = nn.BatchNorm2d(64)
        # self.relu = nn.ReLU(inplace=True)
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.Conv1 = conv_block(in_ch, filters[0])

        self.layer1 = self._make_layer(BasicBlock, filters[1], 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, filters[2], 2, stride=1)
        self.layer3 = self._make_layer(BasicBlock, filters[3], 2, stride=1)
        self.layer4 = self._make_layer(BasicBlock, filters[4], 2, stride=1)

        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        # self.Maxpool5 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Up5 = up_conv(filters[4], filters[3])
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Up_conv2 = conv_block(filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], out_ch, kernel_size=1, stride=1, padding=0)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classification_head = nn.Linear(1024, num_classes_classification)
        self.classification_ct = nn.Linear(1024, 2)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # e1 = self.relu(self.bn1(self.conv1(x)))
        # e1 = self.maxpool(x)
        e1 = self.Conv1(x)

        e2 = self.Maxpool1(self.layer1(e1))
        e3 = self.Maxpool2(self.layer2(e2))
        e4 = self.Maxpool3(self.layer3(e3))
        e5 = self.Maxpool4(self.layer4(e4))

        global_features = self.global_pool(e5)
        global_features = torch.flatten(global_features, 1)
        classification_output = self.classification_head(global_features)
        ct_output = self.classification_ct(global_features)

        d5 = self.Up5(e5)
        d5 = torch.cat((e4, d5), dim=1)

        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((e3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        out = self.Conv(d2)

        #d1 = self.active(out)

        return out, classification_output, ct_output

class Recurrent_block(nn.Module):
    """
    Recurrent Block for R2Unet_CNN
    """
    def __init__(self, out_ch, t=2):
        super(Recurrent_block, self).__init__()

        self.t = t
        self.out_ch = out_ch
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        for i in range(self.t):
            if i == 0:
                x = self.conv(x)
            out = self.conv(x + x)
        return out

import torch
import torch.nn as nn
from swin import SwinTransformer

class SwinFCNWithClassification(nn.Module):
    def __init__(self, img_size=256, patch_size=4, in_chans=1, num_classes=5, num_classes_classifier=5, 
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], 
                 window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, 
                 use_checkpoint=False, fused_window_process=False):
        super(SwinFCNWithClassification, self).__init__()

        # Swin Transformer Encoder
        self.encoder = SwinTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,   # 使用 num_classes 来设置编码器的类别数，但不用于分类
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            fused_window_process=fused_window_process
        )

        # Decoder (Up-sampling)
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, 256, kernel_size=1),  # 从编码器输出的特征维度转换
            nn.ReLU(),
            nn.Conv2d(256, num_classes, kernel_size=1)  # 输出分割结果
        )
        
        # 分类头（从编码器的输出特征中进行分类）
        self.avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化，将特征图转换为一个向量
            nn.Flatten(),
        )
        self.cls_view = nn.Linear(embed_dim * 2 ** (len(depths) - 1), num_classes_classifier)  # 通过一个线性层进行分类
        self.cls_ct = nn.Linear(embed_dim * 2 ** (len(depths) - 1), 2)  # 通过一个线性层进行分类
        self.cls_disease = nn.Linear(embed_dim * 2 ** (len(depths) - 1), 2)

        self.Up4 = up_conv(768, 384)
        self.Up_conv4 = conv_block(768, 384)

        self.Up3 = up_conv(384, 192)
        self.Up_conv3 = conv_block(384, 192)

        self.Up2 = up_conv(192, 96)
        self.Up_conv2 = conv_block(192, 96)

        self.Up1 = nn.Sequential(
            up_conv(96, 48),
            up_conv(48, 32)
        )

        self.Conv = nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0)
        # self.seg_head = nn.Conv2d(96, 1, kernel_size=1, stride=1, padding=0)
        

    def forward(self, x):
        # 通过编码器提取特征
        map_list, encoded_features = self.encoder.forward_features(x)
        e1, e2, e3, e4, e5 = map_list
        
        # 解码器得到分割掩码
        d4 = self.Up4(e4)
        d4 = torch.cat((e3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        d1 = self.Up1(d2)
        seg_mask = self.Conv(d1)
        
        return seg_mask, self.cls_view(encoded_features), self.cls_ct(encoded_features), self.cls_disease(encoded_features)
    

class SwinCLS(nn.Module):
    def __init__(self, img_size=256, patch_size=4, in_chans=1, num_classes=5,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], 
                 window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, 
                 use_checkpoint=False, fused_window_process=False):
        super(SwinCLS, self).__init__()

        # Swin Transformer Encoder
        self.encoder = SwinTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,   # 使用 num_classes 来设置编码器的类别数，但不用于分类
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            fused_window_process=fused_window_process
        )
        self.cls_disease = nn.Linear(embed_dim * 2 ** (len(depths) - 1), 2)

    def forward(self, x):
        # 通过编码器提取特征
        _, encoded_features = self.encoder.forward_features(x)
        
        return self.cls_disease(encoded_features)
    

class ResNetBinaryClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNetBinaryClassifier, self).__init__()
        self.resnet = resnet50(pretrained=True)
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1, 
            out_channels=self.resnet.conv1.out_channels, 
            kernel_size=self.resnet.conv1.kernel_size, 
            stride=self.resnet.conv1.stride, 
            padding=self.resnet.conv1.padding, 
            bias=False
        )
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
        
    def forward(self, x):
        # 前向传播
        x = self.resnet(x)
        return x


if __name__ == '__main__':
    # model = ResU_Net(in_ch=1)
    model = SwinFCNWithClassification(depths=[2, 2, 18, 2], num_heads=[3, 6, 12, 24])
    input_image = torch.randn((4, 1, 256, 256))  # 1个样本，1个通道，256x256的图像
    seg_out, cls_out, ct = model(input_image)

    print("Segmentation output shape:", seg_out.shape)
    print("Classification output shape:", cls_out.shape)
    print("CT shape:", ct.shape)
