# -*- coding: utf-8 -*-
"""
An implementation of the 3D U-Net paper:
     Özgün Çiçek, Ahmed Abdulkadir, Soeren S. Lienkamp, Thomas Brox, Olaf Ronneberger:
     3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. 
     MICCAI (2) 2016: 424-432
Note that there are some modifications from the original paper, such as
the use of batch normalization, dropout, and leaky relu here.
The implementation is borrowed from: https://github.com/ozan-oktay/Attention-Gated-Networks
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn import Dropout, LayerNorm, Softmax

from utils.model_process import init_weights

# SCD head defaults (see SCDHead): starting value of the scale s, and the norm floor.
# A random head already clears FixMatch's 0.95 threshold for ~6% of voxels at s=16 and
# ~33% at s=30 (FLARE10 batches), so the first pseudo-labels would come from random
# directions; at s=8 none do.
SCD_SCALE_INIT = 8.0
SCD_EPS = 1e-8

def kaiming_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model

class UnetConv3_sigmoid(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm, kernel_size=(3,3,1), padding_size=(1,1,0), init_stride=(1,1,1)):
        super(UnetConv3_sigmoid, self).__init__()

        if is_batchnorm:
            self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
                                       nn.InstanceNorm3d(out_size),
                                       nn.Sigmoid(),)
            self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
                                       nn.InstanceNorm3d(out_size),
                                       nn.Sigmoid(),)
        else:
            self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
                                       nn.Sigmoid(),)
            self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
                                       nn.Sigmoid(),)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs
    
class Encoder_sigmoid(nn.Module):
    def __init__(self, params):
        super(Encoder_sigmoid, self).__init__()

        self.params = params
        self.is_batchnorm = self.params['is_batchnorm']
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        
        self.conv1 = UnetConv3_sigmoid(self.in_chns, self.ft_chns[0], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = UnetConv3_sigmoid(self.ft_chns[0], self.ft_chns[1], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = UnetConv3_sigmoid(self.ft_chns[1], self.ft_chns[2], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = UnetConv3_sigmoid(self.ft_chns[2], self.ft_chns[3], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.center = UnetConv3_sigmoid(self.ft_chns[3], self.ft_chns[4], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        
        self.dropout = nn.Dropout(p=0.3)
        
    def forward(self, inputs):
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)
        
        center = self.center(maxpool4)
        center = self.dropout(center)
        
        return [conv1, conv2, conv3, conv4, center]

class UnetUp3_CT_sigmoid(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm=True):
        super(UnetUp3_CT_sigmoid, self).__init__()
        self.conv = UnetConv3_sigmoid(in_size + out_size, out_size, is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.up = nn.Upsample(scale_factor=(2, 2, 2), mode='trilinear')

        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('UnetConv3') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, inputs1, inputs2):
        outputs2 = self.up(inputs2)
        offset = outputs2.size()[2] - inputs1.size()[2]
        if offset != 0:
            padding = 2 * [offset // 2, offset // 2, 0]
            outputs1 = F.pad(inputs1, padding)
        else:
            outputs1 = inputs1
        cat_feature = torch.cat([outputs1, outputs2], 1)
        return self.conv(cat_feature)
    
class Decoder_wtcls_sigmoid(nn.Module):
    def __init__(self, params, in_channels=3, is_batchnorm=True):
        super(Decoder_wtcls_sigmoid, self).__init__()
        # self.is_batchnorm = is_batchnorm 
        self.params = params
        self.is_batchnorm = self.params['is_batchnorm']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        # upsampling
        self.up_concat4 = UnetUp3_CT_sigmoid(self.ft_chns[4], self.ft_chns[3], is_batchnorm)
        self.up_concat3 = UnetUp3_CT_sigmoid(self.ft_chns[3], self.ft_chns[2], is_batchnorm)
        self.up_concat2 = UnetUp3_CT_sigmoid(self.ft_chns[2], self.ft_chns[1], is_batchnorm)
        self.up_concat1 = UnetUp3_CT_sigmoid(self.ft_chns[1], self.ft_chns[0], is_batchnorm)

        # final conv (without any concat)
        self.dropout = nn.Dropout(p=0.3)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')
                
    def forward(self, features, consist=False):
        conv1, conv2, conv3, conv4, center = features[:]
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        up1 = self.dropout(up1)
        if consist:
            return center, up1
        return up1

class unet_3D_sigmoid(nn.Module):
    def __init__(self, in_chns, class_num):
        super(unet_3D_sigmoid, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.params = params
        self.encoder = Encoder_sigmoid(self.params)
        self.decoder = Decoder_wtcls_sigmoid(self.params)
        self.classifier = nn.Conv3d(self.params['feature_chns'][0], class_num, 1)

    def forward(self, inputs, comp_drop=None, feature_need=False, consist=False):
        features = self.encoder(inputs)
        if comp_drop != None:
            for i in range(0, len(features)):
                features[i] = features[i] * comp_drop[i].unsqueeze(2).unsqueeze(3).unsqueeze(4)
            
            out = self.decoder(features)
            return out
        feature_final = self.decoder(features, consist=consist)
        if consist:
            center, feature_final = feature_final[0], feature_final[1]
        out = self.classifier(feature_final)
        if feature_need:
            if consist:
                return out, center, feature_final
            return out, feature_final
        return out

class UnetConv3(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm, kernel_size=(3,3,1), padding_size=(1,1,0), init_stride=(1,1,1)):
        super(UnetConv3, self).__init__()

        if is_batchnorm:
            self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
                                       nn.InstanceNorm3d(out_size),
                                       nn.ReLU(inplace=True),)
            self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
                                       nn.InstanceNorm3d(out_size),
                                       nn.ReLU(inplace=True),)
        else:
            self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
                                       nn.ReLU(inplace=True),)
            self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
                                       nn.ReLU(inplace=True),)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs
    
class Encoder(nn.Module):
    def __init__(self, params):
        super(Encoder, self).__init__()

        self.params = params
        self.is_batchnorm = self.params['is_batchnorm']
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        
        self.conv1 = UnetConv3(self.in_chns, self.ft_chns[0], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = UnetConv3(self.ft_chns[0], self.ft_chns[1], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = UnetConv3(self.ft_chns[1], self.ft_chns[2], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = UnetConv3(self.ft_chns[2], self.ft_chns[3], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.center = UnetConv3(self.ft_chns[3], self.ft_chns[4], self.is_batchnorm, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        
        self.dropout = nn.Dropout(p=0.3)
        
    def forward(self, inputs):
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)
        
        center = self.center(maxpool4)
        center = self.dropout(center)
        
        return [conv1, conv2, conv3, conv4, center]

class UnetUp3_CT(nn.Module):
    def __init__(self, in_size, out_size, is_batchnorm=True):
        super(UnetUp3_CT, self).__init__()
        self.conv = UnetConv3(in_size + out_size, out_size, is_batchnorm, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.up = nn.Upsample(scale_factor=(2, 2, 2), mode='trilinear')

        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('UnetConv3') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, inputs1, inputs2, deep=False):
        outputs2 = self.up(inputs2)
        offset = outputs2.size()[2] - inputs1.size()[2]
        if offset != 0:
            padding = 2 * [offset // 2, offset // 2, 0]
            outputs1 = F.pad(inputs1, padding)
        else:
            outputs1 = inputs1
        cat_feature = torch.cat([outputs1, outputs2], 1)
        if deep:
            return self.conv(cat_feature), cat_feature
        return self.conv(cat_feature)
    
class Decoder_wtcls(nn.Module):
    def __init__(self, params, in_channels=3, is_batchnorm=True):
        super(Decoder_wtcls, self).__init__()
        # self.is_batchnorm = is_batchnorm 
        self.params = params
        self.is_batchnorm = self.params['is_batchnorm']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        # upsampling
        self.up_concat4 = UnetUp3_CT(self.ft_chns[4], self.ft_chns[3], is_batchnorm)
        self.up_concat3 = UnetUp3_CT(self.ft_chns[3], self.ft_chns[2], is_batchnorm)
        self.up_concat2 = UnetUp3_CT(self.ft_chns[2], self.ft_chns[1], is_batchnorm)
        self.up_concat1 = UnetUp3_CT(self.ft_chns[1], self.ft_chns[0], is_batchnorm)

        # final conv (without any concat)
        self.dropout = nn.Dropout(p=0.3)

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')
                
    def forward(self, features, deep=False, consist=False):
        conv1, conv2, conv3, conv4, center = features[:]
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2, deep=deep)
        return up1
    
class unet_3D_wtcls(nn.Module):
    def __init__(self, in_chns, class_num):
        super(unet_3D_wtcls, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.params = params
        self.encoder = Encoder(self.params)
        self.decoder = Decoder_wtcls(self.params)
        self.classifier = nn.Conv3d(self.params['feature_chns'][0], class_num, 1)

    def forward(self, inputs, feature_need=False):
        features = self.encoder(inputs)
        feature_final = self.decoder(features)

        out = self.classifier(feature_final)

        if feature_need:
            return out, feature_final

        return out


def _inverse_softplus(value):
    """The θ for which ``softplus(θ) == value``, for value > 0."""
    value = float(value)
    if value <= 0:
        raise ValueError(f'SCD scale must be positive, got {value}')
    if value < 20:
        return math.log(math.expm1(value))
    return value + math.log1p(-math.exp(-value))


def _class_weight_container(conv):
    """The network's pointwise class conv. The heads below keep that very module in the tree,
    so for one seed every head starts from the weights ``unet_3D_wtcls`` starts from."""
    if tuple(conv.kernel_size) != (1, 1, 1) or conv.groups != 1:
        raise ValueError('class weights must come from a pointwise conv')
    return conv


def _class_weight_dot(weight, feature):
    """``w_c^T f_i`` for every class and voxel, in fp32 even under autocast.

    The head is a 16-channel dot product, so the exact math is cheap, while bf16 or TF32
    would quantise normalised weights and features. matmul (not conv) keeps cudnn's TF32
    conv path out of it.
    """
    with torch.autocast(device_type=feature.device.type, enabled=False):
        n, _, *space = feature.shape
        logits = torch.matmul(weight.float().flatten(1), feature.float().flatten(2))
        return logits.view(n, -1, *space)


class WeightNormHead(nn.Module):
    """Weight-normalised linear head: ``z_ic = (w_c / ||w_c||)^T f_i + b_c``.

    Only the class-weight norm leaves the logits. The feature norm and the bias stay, so a
    voxel's confidence can still grow with ``||f_i||``. This is the step between the linear
    head and :class:`SCDHead` (arm A1 in docs/SCD_HEAD_STAGE1_EXPERIMENTS.md). The feature
    gradient is ``Ŵ^T (p - y)`` with Ŵ the unit class weights: the same direction as for the
    linear head, up to the per-class scaling by ``1 / ||w_c||``.
    """

    def __init__(self, conv, eps=SCD_EPS):
        super().__init__()
        self.proj = _class_weight_container(conv)
        self.eps = float(eps)

    def forward(self, feature):
        weight = F.normalize(self.proj.weight, dim=1, eps=self.eps)
        return _class_weight_dot(weight, feature) + self.proj.bias.float().view(1, -1, 1, 1, 1)


class SCDHead(nn.Module):
    r"""Semantic-Confidence Decoupled head.

    Standard head: ``z_ic = w_c^T f_i + b_c``.
    SCD head:      ``z_ic = s * (w_c^T f_i) / (||w_c|| ||f_i||)``.

    ``conv`` is the network's pointwise class conv and only supplies the class weights
    ``w_c``; its bias is dropped. Keeping that conv in the module tree preserves the
    init order, so for one seed ``unet_3D_wtcls_scd`` starts from exactly the weights
    ``unet_3D_wtcls`` starts from and only the head's functional form differs.

    ``s`` is a single positive global scale. It is stored as ``s = softplus(scale_raw)``
    so it cannot leave ``(0, inf)`` without clamping. It is listed in ``no_weight_decay``
    because a weight decay on it would pull the temperature down for reasons unrelated
    to the loss. With ``learn_scale=False`` it becomes a buffer and stays at
    ``scale_init``.

    With cosine similarities in [-1, 1] the logits span ``[-s, s]``, so the softmax
    confidence of a voxel is bounded by its angular margin: no feature-norm or
    weight-norm growth can raise it further. With f̂ = f / ||f||, the feature gradient

        ∇_f L = (s / ||f||) (I - f̂ f̂ᵀ) Ŵᵀ (p - y)

    lies in the tangent space of the feature direction, so the head's gradient cannot
    move a voxel's confidence by stretching ``f`` along itself.
    """

    no_weight_decay = ('scale_raw',)

    def __init__(self, conv, scale_init=SCD_SCALE_INIT, eps=SCD_EPS, learn_scale=True):
        super().__init__()
        self.proj = _class_weight_container(conv)
        self.proj.bias = None
        self.eps = float(eps)
        raw = torch.tensor(_inverse_softplus(scale_init))
        if learn_scale:
            self.scale_raw = nn.Parameter(raw)
        else:
            self.register_buffer('scale_raw', raw)

    @property
    def scale(self):
        return F.softplus(self.scale_raw)

    def forward(self, feature):
        with torch.autocast(device_type=feature.device.type, enabled=False):
            unit_feature = F.normalize(feature.float(), dim=1, eps=self.eps)
            unit_weight = F.normalize(self.proj.weight, dim=1, eps=self.eps)
            return self.scale * _class_weight_dot(unit_weight, unit_feature)


class unet_3D_wtcls_scd(unet_3D_wtcls):
    """``unet_3D_wtcls`` whose pointwise class conv is read through :class:`SCDHead`.

    The parent constructor builds the standard linear head first, so the random stream
    up to and including the head matches ``unet_3D_wtcls``, and ``kaiming_normal_init_weight``
    re-initialises the same conv in the same order.
    """

    def __init__(self, in_chns, class_num, scale_init=SCD_SCALE_INIT, eps=SCD_EPS, learn_scale=True):
        super().__init__(in_chns, class_num)
        self.classifier = SCDHead(self.classifier, scale_init=scale_init, eps=eps, learn_scale=learn_scale)


class unet_3D_wtcls_wn(unet_3D_wtcls):
    """``unet_3D_wtcls`` whose pointwise class conv is read through :class:`WeightNormHead`
    (same init-order property as ``unet_3D_wtcls_scd``)."""

    def __init__(self, in_chns, class_num, eps=SCD_EPS):
        super().__init__(in_chns, class_num)
        self.classifier = WeightNormHead(self.classifier, eps=eps)


class unet_3D_wtcls_deep(nn.Module):
    """3D U-Net with switchable dropout and deep supervision.

    - set_dropout(False) disables all dropout (use for teacher / EMA inference).
    - forward(return_aux=True) returns auxiliary logits for deep supervision.
    - Backward compatible with unet_3D_wtcls when return_aux=False.
    """

    def __init__(self, in_chns, class_num):
        super(unet_3D_wtcls_deep, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.params = params
        ft = params['feature_chns']

        self.enc1 = UnetConv3(in_chns, ft[0], True, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.enc2 = UnetConv3(ft[0], ft[1], True, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.enc3 = UnetConv3(ft[1], ft[2], True, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.enc4 = UnetConv3(ft[2], ft[3], True, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.enc_center = UnetConv3(ft[3], ft[4], True, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.enc_dropout = nn.Dropout(p=0.3)

        self.up4 = UnetUp3_CT(ft[4], ft[3], True)
        self.up3 = UnetUp3_CT(ft[3], ft[2], True)
        self.up2 = UnetUp3_CT(ft[2], ft[1], True)
        self.up1 = UnetUp3_CT(ft[1], ft[0], True)
        self.dec_dropout = nn.Dropout(p=0.3)

        self.classifier = nn.Conv3d(ft[0], class_num, 1)
        self.aux_cls_1 = nn.Conv3d(ft[1], class_num, 1)
        self.aux_cls_2 = nn.Conv3d(ft[2], class_num, 1)

        self._dropout_active = True

    def set_dropout(self, active: bool):
        self._dropout_active = active

    def forward(self, inputs, feature_need=False, return_aux=False):
        c1 = self.enc1(inputs)
        c2 = self.enc2(self.maxpool(c1))
        c3 = self.enc3(self.maxpool(c2))
        c4 = self.enc4(self.maxpool(c3))
        center = self.enc_center(self.maxpool(c4))
        if self._dropout_active:
            center = self.enc_dropout(center)

        d4 = self.up4(c4, center)
        d3 = self.up3(c3, d4)
        d2 = self.up2(c2, d3)
        d1 = self.up1(c1, d2)
        if self._dropout_active:
            d1 = self.dec_dropout(d1)

        out = self.classifier(d1)

        if not return_aux:
            if feature_need:
                return out, d1
            return out

        target_size = out.shape[2:]
        aux1 = F.interpolate(self.aux_cls_1(d2), size=target_size, mode='trilinear', align_corners=False)
        aux2 = F.interpolate(self.aux_cls_2(d3), size=target_size, mode='trilinear', align_corners=False)

        if feature_need:
            return out, d1, [aux1, aux2]
        return out, [aux1, aux2]


class unet_3D_lab2(nn.Module):
    def __init__(self, in_chns, class_num, deep=False):
        super(unet_3D_lab2, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.deep = deep
        self.params = params
        self.encoder = Encoder(self.params)
        self.decoder = Decoder_wtcls(self.params)
        self.classifier = nn.Conv3d(self.params['feature_chns'][0], class_num, 1)

    def forward(self, inputs, comp_drop=None, feature_need=False, lab7=False):
        features = self.encoder(inputs)
        if comp_drop != None:
            for i in range(0, len(features)):
                features[i] = features[i] * comp_drop[i].unsqueeze(2).unsqueeze(3).unsqueeze(4)
            
            out = self.decoder(features)
            return out
        feature_final = self.decoder(features, deep=self.deep)
        if self.deep:
            feature_final, deep_feature = feature_final[0], feature_final[1]
        if lab7:
            feature_final = torch.cat([inputs, feature_final], dim=1)
        out = self.classifier(feature_final)
        if feature_need and self.deep:
            return out, deep_feature
        elif feature_need and not self.deep:
            return out, feature_final
        return out

    @staticmethod
    def apply_argmax_softmax(pred):
        log_p = F.softmax(pred, dim=1)

        return log_p

    def lock_backbone(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False


def _diffusion_alpha_bar_cosine(t):
    t = torch.as_tensor(t, dtype=torch.float32)
    t = t.clamp(0.0, 1.0)
    alpha_bar = torch.cos(t * torch.pi / 2.0).pow(2)
    return alpha_bar.clamp(1e-4, 0.999)


def _diffusion_ddim_update_x0_pred(y_t, x0_pred, t_cur, t_next):
    t_cur = torch.as_tensor(t_cur, device=y_t.device, dtype=torch.float32)
    t_next = torch.as_tensor(t_next, device=y_t.device, dtype=torch.float32)
    if t_cur.dim() == 0:
        t_cur = t_cur.expand(y_t.shape[0])
    if t_next.dim() == 0:
        t_next = t_next.expand(y_t.shape[0])
    if t_cur.dim() > 1:
        t_cur = t_cur.view(t_cur.shape[0])
    if t_next.dim() > 1:
        t_next = t_next.view(t_next.shape[0])
    a_cur = _diffusion_alpha_bar_cosine(t_cur).to(device=y_t.device, dtype=y_t.dtype).view(y_t.shape[0], 1, 1, 1, 1)
    a_next = _diffusion_alpha_bar_cosine(t_next).to(device=y_t.device, dtype=y_t.dtype).view(y_t.shape[0], 1, 1, 1, 1)
    eps = (y_t - a_cur.sqrt() * x0_pred) / (1.0 - a_cur).clamp_min(1e-6).sqrt()
    y_next = a_next.sqrt() * x0_pred + (1.0 - a_next).clamp_min(0.0).sqrt() * eps
    return torch.nan_to_num(y_next, nan=0.0, posinf=0.0, neginf=0.0)


class unet_3D_diffusion(nn.Module):
    def __init__(self, in_chns, class_num):
        super(unet_3D_diffusion, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'time_channels': 32,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.params = params
        self.encoder = Encoder(self.params)
        self.decoder = Decoder_wtcls(self.params)
        # self.classifier = nn.Conv3d(self.params['feature_chns'][0], class_num, 1)

        # denoiser
        self.mask_repr_mode = 'onehot'
        self.mask_repr_channels = class_num
        self.cond_channels = 32
        self.time_channels = self.params['time_channels']
        self.time_embedding = SinusoidalTimeEmbedding(self.time_channels)
        self.cond_proj = nn.Sequential(
            nn.Conv3d(self.params['feature_chns'][0], self.cond_channels, 1),
            nn.InstanceNorm3d(self.cond_channels),
            nn.ReLU(inplace=True),
        )
        denoise_in_channels = self.mask_repr_channels + self.mask_repr_channels + self.cond_channels + self.time_channels
        self.denoiser = nn.Sequential(
            nn.Conv3d(denoise_in_channels, 64, 3, padding=1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),

            nn.Conv3d(64, 64, 3, padding=1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),

            nn.Conv3d(64, self.mask_repr_channels, 1),
        )
        rgb_denoise_in_channels = 3 + 3 + self.cond_channels + self.time_channels
        self.rgb_denoiser = nn.Sequential(
            nn.Conv3d(rgb_denoise_in_channels, 64, 3, padding=1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),

            nn.Conv3d(64, 64, 3, padding=1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),

            nn.Conv3d(64, 3, 1),
        )


    def feature_get(self, inputs):
        features = self.encoder(inputs)
        feature_final = self.decoder(features)

        return feature_final

    def forward_denoise(self, noisy_cmap, feature_cond, t, self_cond=None):
        B = noisy_cmap.shape[0]
        if self_cond is None:
            self_cond = torch.zeros_like(noisy_cmap)
        cond = self.cond_proj(feature_cond)

        if cond.shape[2:] != noisy_cmap.shape[2:]:
            cond = F.interpolate(
                cond,
                size=noisy_cmap.shape[2:],
                mode='trilinear',
                align_corners=False,
            )

        if t.dim() == 0:
            t = t.expand(B)
        elif t.dim() > 1:
            t = t.view(B)
        t_emb = self.time_embedding(t)
        t_map = t_emb[:, :, None, None, None].expand(
            -1, -1, noisy_cmap.shape[2], noisy_cmap.shape[3], noisy_cmap.shape[4])
        denoise_input = torch.cat([noisy_cmap, self_cond, cond, t_map], dim=1)
        if noisy_cmap.shape[1] == 3 and self.mask_repr_channels != 3:
            pred_logits = self.rgb_denoiser(denoise_input)
        else:
            pred_logits = self.denoiser(denoise_input)

        return pred_logits

    def forward(self, noisy_cmap, feature_cond, t, self_cond=None):
        return self.forward_denoise(noisy_cmap, feature_cond, t, self_cond=self_cond)

    @torch.no_grad()
    def sample_reverse(self, feature_cond, shape, num_steps=3, init=None, self_condition=True):
        B, C, D, H, W = shape
        if init is None:
            y = torch.randn(shape, device=feature_cond.device, dtype=feature_cond.dtype)
        else:
            y = init.to(device=feature_cond.device, dtype=feature_cond.dtype)
        self_cond = torch.zeros_like(y)
        ts = torch.linspace(1.0, 0.0, int(num_steps) + 1, device=feature_cond.device)
        logits = None

        for k in range(int(num_steps)):
            t_cur = torch.full((B,), float(ts[k].item()), device=feature_cond.device)
            t_next = torch.full((B,), float(ts[k + 1].item()), device=feature_cond.device)
            logits = self.forward_denoise(
                noisy_cmap=y,
                feature_cond=feature_cond,
                t=t_cur,
                self_cond=self_cond if self_condition else None,
            )
            prob = torch.softmax(logits, dim=1)
            if self_condition:
                self_cond = prob.detach()
            y = _diffusion_ddim_update_x0_pred(
                y_t=y,
                x0_pred=prob.detach(),
                t_cur=t_cur,
                t_next=t_next,
            )

        return logits


# ===== SDF-FLOW ABLATION STAGE 1: SDF auxiliary prediction head =====
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, t):
        if t.dim() > 1:
            t = t.view(t.shape[0])
        half = self.channels // 2
        device = t.device
        freq = torch.exp(
            -torch.log(torch.tensor(10000.0, device=device))
            * torch.arange(half, device=device).float()
            / max(half - 1, 1)
        )
        emb = t.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.channels % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class unet_3D_wtcls_sdf_flow(nn.Module):
    def __init__(self, in_chns, class_num):
        super(unet_3D_wtcls_sdf_flow, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.params = params
        self.encoder = Encoder(self.params)
        self.decoder = Decoder_wtcls(self.params)
        self.classifier = nn.Conv3d(self.params['feature_chns'][0], class_num, 1)
        self.sdf_head = nn.Sequential(
            nn.Conv3d(self.params['feature_chns'][0], self.params['feature_chns'][0], 3, padding=1),
            nn.InstanceNorm3d(self.params['feature_chns'][0]),
            nn.ReLU(inplace=True),
            nn.Conv3d(self.params['feature_chns'][0], class_num, 1),
        )
        self.time_channels = 16
        self.time_embedding = SinusoidalTimeEmbedding(self.time_channels)
        flow_in_channels = class_num + in_chns + self.params['feature_chns'][0] + self.time_channels
        self.flow_head = nn.Sequential(
            nn.Conv3d(flow_in_channels, 32, 3, padding=1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, 3, padding=1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, class_num, 1),
        )
        for head in (self.sdf_head, self.flow_head):
            for m in head.modules():
                if isinstance(m, nn.Conv3d):
                    torch.nn.init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        m.bias.data.zero_()
                elif isinstance(m, nn.InstanceNorm3d):
                    if m.weight is not None:
                        m.weight.data.fill_(1)
                    if m.bias is not None:
                        m.bias.data.zero_()

    def forward(self, inputs, feature_need=False, return_aux=False,
                flow_sdf=None, flow_t=None, return_flow=False):
        features = self.encoder(inputs)
        feature_final = self.decoder(features)
        logits = self.classifier(feature_final)

        if return_aux or return_flow:
            out = {
                'logits': logits,
                'feature': feature_final,
                'sdf_pred': self.sdf_head(feature_final),
            }
            if return_flow:
                if flow_sdf is None or flow_t is None:
                    raise ValueError('flow_sdf and flow_t must be provided when return_flow=True')
                if flow_t.dim() == 1:
                    t = flow_t
                else:
                    t = flow_t.view(flow_t.shape[0])
                t_embed = self.time_embedding(t)
                t_embed_map = t_embed[:, :, None, None, None].expand(
                    -1, -1, inputs.shape[2], inputs.shape[3], inputs.shape[4]
                )
                flow_input = torch.cat([flow_sdf, inputs, feature_final, t_embed_map], dim=1)
                out['flow_v'] = self.flow_head(flow_input)
            return out

        if feature_need:
            return logits, feature_final

        return logits


def _make_norm_3d(num_features, normalization):
    if normalization == 'batchnorm':
        return nn.BatchNorm3d(num_features)
    if normalization == 'instancenorm':
        return nn.InstanceNorm3d(num_features)
    if normalization in (None, 'none'):
        return nn.Identity()
    raise ValueError(f'Unsupported normalization: {normalization}')


class SKCDFUnetConv3(nn.Module):
    def __init__(self, in_size, out_size, normalization, kernel_size=(3, 3, 1), padding_size=(1, 1, 0), init_stride=(1, 1, 1)):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
            _make_norm_3d(out_size, normalization),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
            _make_norm_3d(out_size, normalization),
            nn.ReLU(inplace=True),
        )
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs


class SKCDFUnetUp3(nn.Module):
    def __init__(self, in_size, out_size, normalization):
        super().__init__()
        self.conv = SKCDFUnetConv3(
            in_size + out_size, out_size, normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1)
        )
        self.up = nn.Upsample(scale_factor=(2, 2, 2), mode='trilinear')
        for m in self.children():
            if m.__class__.__name__.find('SKCDFUnetConv3') != -1:
                continue
            init_weights(m, init_type='kaiming')

    def forward(self, inputs1, inputs2):
        outputs2 = self.up(inputs2)
        offset = outputs2.size()[2] - inputs1.size()[2]
        padding = 2 * [offset // 2, offset // 2, 0]
        outputs1 = F.pad(inputs1, padding)
        return self.conv(torch.cat([outputs1, outputs2], 1))


class SKCDFEncoder(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.normalization = self.params['normalization']

        self.conv1 = SKCDFUnetConv3(self.in_chns, self.ft_chns[0], self.normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv2 = SKCDFUnetConv3(self.ft_chns[0], self.ft_chns[1], self.normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv3 = SKCDFUnetConv3(self.ft_chns[1], self.ft_chns[2], self.normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.conv4 = SKCDFUnetConv3(self.ft_chns[2], self.ft_chns[3], self.normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.center = SKCDFUnetConv3(self.ft_chns[3], self.ft_chns[4], self.normalization, kernel_size=(3, 3, 3), padding_size=(1, 1, 1))
        self.dropout = nn.Dropout(p=0.3) if self.params['has_dropout'] else nn.Identity()

    def forward(self, inputs):
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)
        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)
        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)
        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)
        center = self.center(maxpool4)
        center = self.dropout(center)
        return [conv1, conv2, conv3, conv4, center]


class SKCDFDecoder(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.ft_chns = self.params['feature_chns']
        self.normalization = self.params['normalization']
        self.up_concat4 = SKCDFUnetUp3(self.ft_chns[4], self.ft_chns[3], self.normalization)
        self.up_concat3 = SKCDFUnetUp3(self.ft_chns[3], self.ft_chns[2], self.normalization)
        self.up_concat2 = SKCDFUnetUp3(self.ft_chns[2], self.ft_chns[1], self.normalization)
        self.up_concat1 = SKCDFUnetUp3(self.ft_chns[1], self.ft_chns[0], self.normalization)
        self.dropout = nn.Dropout(p=0.3) if self.params['has_dropout'] else nn.Identity()

    def forward(self, features):
        conv1, conv2, conv3, conv4, center = features[:]
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        return self.dropout(up1)


class SKCDFBranch(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.decoder = SKCDFDecoder(params)
        self.out_conv9 = nn.Conv3d(self.params['feature_chns'][0], self.params['class_num'], kernel_size=1)
        self.out_conv9_abc = nn.Conv3d(self.params['feature_chns'][0], self.params['class_num'], kernel_size=1)
        init_weights(self.out_conv9, init_type='kaiming')
        init_weights(self.out_conv9_abc, init_type='kaiming')

    def forward(self, features, feature_need=False):
        feature_final = self.decoder(features)
        logits = self.out_conv9(feature_final)
        aux_logits = self.out_conv9_abc(feature_final)
        if feature_need:
            return logits, aux_logits, feature_final
        return logits, aux_logits


class TokenLearner_Global(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=(4,8,8), patch_size=(4,8,8), in_chans=1, embed_dim=256): # 8 512
        super().__init__()
        num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1] * (img_size[2] // patch_size[2])) #32
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.map_in = nn.Sequential(nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),nn.GELU())

    def forward(self, x): #bc,1,dhw,
        x = self.proj(x) # bc,dhw,1,1,1
        x = x.flatten(2) # bc,dhw,1
        x = x.transpose(1, 2) # bc,1,dhw
        return x


class TokenLearner_Local(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=(4,8,8), patch_size=(2,2,2), in_chans=1, embed_dim=8): # 8 512
        super().__init__()
        num_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1] * (img_size[2] // patch_size[2])) #32
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.map_in = nn.Sequential(nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),nn.GELU())

    def forward(self, x): #bc,1,d,h,w
        x = self.proj(x) # bc,p1p2p3,d/p1,h/p2,w/p3
        x = x.flatten(2) # bc,p1p2p3,dhw/p1p2p3
        x = x.transpose(1, 2) # bc,dhw/p1p2p3,p1p2p3
        return x


class Cross_Attention_Global(nn.Module): #
    def __init__(self, num_heads, embedding_channels, attention_dropout_rate):
        super().__init__()
        self.KV_size = embedding_channels * num_heads


        self.num_heads = num_heads
        self.attention_head_size = embedding_channels
        self.q = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.k = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.v = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.psi = nn.InstanceNorm2d(1)

        self.softmax = Softmax(dim=3)

        self.out = nn.Linear(embedding_channels * self.num_heads, embedding_channels, bias=False)

        self.attn_dropout = Dropout(attention_dropout_rate)
        self.proj_dropout = Dropout(attention_dropout_rate)

    def multi_head_rep(self, x):  # (b/2,hw,embedding_channels * self.num_heads)
        new_x_shape = x.size()[:-1] + (
        self.num_heads, self.attention_head_size)  # (b/2,hw,self.num_heads,embedding_channels)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)  # (b/2,self.num_heads,hw,embedding_channels)



    def forward(self, emb,pred_type):
        if pred_type=="labeled":


            emb_l, emb_u = torch.split(emb, emb.size(0) // 2, dim=0)

            _, N, C = emb_u.size() #(b/2,hwd,c)



            q_u2l = self.q(emb_u.detach())  # (2,hw,embedding_channels * self.num_heads)
            k_u2l = self.k(emb_l)  # (2,hw,embedding_channels * self.num_heads)
            v_u2l = self.v(emb_l)  # (2,hw,embedding_channels * self.num_heads)

            batch_size = q_u2l.size(0)

            k_u2l = rearrange(k_u2l, 'b n c -> n (b c)')  # (hw,2 *embedding_channels * self.num_heads)
            v_u2l = rearrange(v_u2l, 'b n c -> n (b c)')  # (hw,2 *embedding_channels * self.num_heads)

            k_u2l = repeat(k_u2l, 'n bc -> r n bc', r=batch_size)  # (2,hw,2 *embedding_channels * self.num_heads)
            v_u2l = repeat(v_u2l, 'n bc -> r n bc', r=batch_size)  # (2,hw,2 *embedding_channels * self.num_heads)



            q_u2l = q_u2l.unsqueeze(1).transpose(-1, -2)  # (2,1,embedding_channels * self.num_heads,hw)
            k_u2l = k_u2l.unsqueeze(1)  # (2 , 1 , hw, 2 * embedding_channels * self.num_heads)
            v_u2l = v_u2l.unsqueeze(1).transpose(-1, -2)  # (2,1,embedding_channels * self.num_heads,hw)


            cross_attn_u2l = torch.matmul(q_u2l, k_u2l)  # (2,1,embedding_channels * self.num_heads,embedding_channels * self.num_heads)
            cross_attn_u2l = self.attn_dropout(self.softmax(self.psi(cross_attn_u2l)))

            cross_attn_u2l = torch.matmul(cross_attn_u2l, v_u2l)  # (2,self.num_heads,embedding_channels,hw)

            cross_attn_u2l = cross_attn_u2l.permute(0, 3, 2, 1).contiguous()  # (2,hw,embedding_channels,self.num_heads)
            new_shape_u2l = cross_attn_u2l.size()[:-2] + (self.KV_size,)  # (2,hw,embedding*num_heads)
            cross_attn_u2l = cross_attn_u2l.view(*new_shape_u2l)  # (2,hw,embedding*num_heads)

            out_u2l = self.out(cross_attn_u2l)
            out_u2l = self.proj_dropout(out_u2l)

            # ==========================================================

            q_l2u = self.q(emb_l)
            k_l2u = self.k(emb_u.detach())
            v_l2u = self.v(emb_u.detach())


            batch_size = q_l2u.size(0)

            k_l2u = rearrange(k_l2u, 'b n c -> n (b c)')
            v_l2u = rearrange(v_l2u, 'b n c -> n (b c)')

            k_l2u = repeat(k_l2u, 'n bc -> r n bc', r=batch_size)
            v_l2u = repeat(v_l2u, 'n bc -> r n bc', r=batch_size)

            q_l2u = q_l2u.unsqueeze(1).transpose(-1, -2)
            k_l2u = k_l2u.unsqueeze(1)
            v_l2u = v_l2u.unsqueeze(1).transpose(-1, -2)


            cross_attn_l2u = torch.matmul(q_l2u, k_l2u)
            cross_attn_l2u = self.attn_dropout(self.softmax(self.psi(cross_attn_l2u)))
            cross_attn_l2u = torch.matmul(cross_attn_l2u,v_l2u)

            cross_attn_l2u = cross_attn_l2u.permute(0, 3, 2, 1).contiguous()
            new_shape_l2u = cross_attn_l2u.size()[:-2] + (self.KV_size,)
            cross_attn_l2u = cross_attn_l2u.view(*new_shape_l2u)

            out_l2u = self.out(cross_attn_l2u)
            out_l2u = self.proj_dropout(out_l2u)

            out = torch.cat([out_l2u, out_u2l], dim=0)
            return out
        if pred_type =="unlabeled":
            emb_l, emb_u = torch.split(emb, emb.size(0) // 2, dim=0)
            _, N, C = emb_u.size()  # (b/2,hwd,c)

            q = self.q(emb)  # (b/2,hw,embedding_channels * self.num_heads)
            k = self.k(emb)
            v = self.v(emb)

            # convert to multi-head representation
            mh_q = self.multi_head_rep(q).transpose(-1,
                                                    -2)  ##(b/2,self.num_heads,hw,embedding_channels)->(b/2,self.num_heads,embedding_channels,hw)
            mh_k = self.multi_head_rep(k)
            mh_v = self.multi_head_rep(v).transpose(-1, -2)

            self_attn = torch.matmul(mh_q, mh_k)  # (b/2,self.num_heads,embedding_channels,embedding_channels)

            self_attn = self.attn_dropout(self.softmax(self.psi(self_attn)))
            self_attn = torch.matmul(self_attn, mh_v)  # (b/2,self.num_heads,embedding_channels,hw)

            self_attn = self_attn.permute(0, 3, 2, 1).contiguous()  # (b/2,hw,embedding_channels,self.num_heads)
            new_shape = self_attn.size()[:-2] + (self.KV_size,)  # (b/2,hw,embedding*num_heads)
            self_attn = self_attn.view(*new_shape)  # (b/2,hw,embedding_channels*num_heads)   concat然后线性层

            out = self.out(self_attn)  # (b/2,hw,embedding_channels)
            out = self.proj_dropout(out)  # (b/2,hw,embedding_channels)
            return out


class Cross_Attention_Global_Block(nn.Module): #4,512,4,8,8
    def __init__(self, num_heads, embedding_channels,attention_dropout_rate):
        super().__init__()
        self.token_learner = TokenLearner_Global(img_size=(4,8,8), patch_size=(4,8,8), in_chans=1, embed_dim=256)
        self.attn_norm = LayerNorm(embedding_channels, eps=1e-6)
        self.attn = Cross_Attention_Global(num_heads, embedding_channels, attention_dropout_rate)
        self.ffn_norm = LayerNorm(embedding_channels, eps=1e-6)

        self.map_out = nn.Sequential(nn.Conv3d(embedding_channels,embedding_channels, kernel_size=1, padding=0),
                                     nn.GELU())
        self.apply(self._init_weights)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x,pred_type):
        if not self.training: #推理模式
            x = torch.cat((x, x))


        b, c, d, h, w = x.shape
        x = x.contiguous().view(b*c, d, h, w).unsqueeze(1)  #bc,1,d,h,w
        x = self.token_learner(x) #bc,1,dhw

        x = rearrange(x, '(b c) 1 (d h w) -> b (d h w) c',b = b, c = c, d = d, h = h, w = w)

        res = x

        x = self.attn_norm(x)
        x = self.attn(x,pred_type)
        x = x + res #residual



        x = self.ffn_norm(x)


        B, n_patch, hidden = x.size() # 4, 256, 512


        x = x.permute(0, 2, 1).contiguous().view(B, hidden, d, h, w)
        x = self.map_out(x)

        if not self.training: #推理模式
            x = torch.split(x, x.size(0) // 2, dim=0)[0]

        return x

class Cross_Attention_Local(nn.Module):
    def __init__(self, num_heads, embedding_channels, attention_dropout_rate,patch_size=(2,2,2)):
        super().__init__()
        self.KV_size = embedding_channels * num_heads
        self.patch_size=patch_size
        self.embedding_channels=embedding_channels
        self.num_heads = num_heads
        self.attention_head_size = embedding_channels
        self.q = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.k = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)
        self.v = nn.Linear(embedding_channels, embedding_channels * self.num_heads, bias=False)



        self.psi = nn.InstanceNorm2d(1)

        self.softmax = Softmax(dim=3)
        self.out = nn.Linear(embedding_channels * self.num_heads, embedding_channels, bias=False)

        self.attn_dropout = Dropout(attention_dropout_rate)
        self.proj_dropout = Dropout(attention_dropout_rate)




    def multi_head_rep(self, x): #(b/2,hw,embedding_channels * self.num_heads)
        new_x_shape = x.size()[:-1] + (self.num_heads, self.attention_head_size) #(b/2,hw,self.num_heads,embedding_channels)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3) #(b/2,self.num_heads,hw,embedding_channels)

    def forward(self, emb,pred_type): # (b d/p1 h/p2 w/p3) (p1 p2 p3) c

        if pred_type=="labeled":

            emb_l, emb_u = torch.split(emb, emb.size(0) // 2, dim=0)
            _, N, C = emb_u.size() # (b/2 d/p1 h/p2 w/p3) (p1 p2 p3) c



            #在不同通道的相同位置做注意力

            q_u2l = self.q(emb_u.detach()) #(b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads) 64,8,1024

            k_u2l = self.k(emb_l) #(b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads)
            v_u2l = self.v(emb_l) #(b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads)

            batch_size = q_u2l.size(0)
            sample_count = batch_size // (2 * 4 * 4)


            k_u2l = rearrange(k_u2l, 'b n c -> n (b c)')  # (p1 p2 p3) (b/2 d/p1 h/p2 w/p3 c num_heads)
            v_u2l = rearrange(v_u2l, 'b n c -> n (b c)')  # (p1 p2 p3) (b/2 d/p1 h/p2 w/p3 c num_heads)

            k_u2l = repeat(k_u2l, 'n bc -> r n bc', r=sample_count)  # (sample_count, ppp, sample_count * d' * h' * w' * embedding_channels * num_heads)
            v_u2l = repeat(v_u2l, 'n bc -> r n bc', r=sample_count)  # (sample_count, ppp, sample_count * d' * h' * w' * embedding_channels * num_heads)

            #(b/2,self.num_head,c*(dhw/p/p/p),ppp)     (r d h w)(p1 p2 p3) (b c heads)

            # (2,1,embedding_channels * self.num_heads,hw)
            mh_q_u2l = rearrange(q_u2l, '(b d h w) (p1 p2 p3) (c heads) -> (b d h w) (c heads) (p1 p2 p3)',   #(b d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                              p1=2,p2=2,p3=2,b=sample_count,d=2,h=4,w=4,c=self.embedding_channels,heads=self.num_heads).unsqueeze(1)

            mh_k_u2l = rearrange(k_u2l, 'r (p1 p2 p3) (b d h w c heads) -> (r d h w)(p1 p2 p3)(b c heads) ',   #(r d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                              r=sample_count,p1=2,p2=2,p3=2,b=sample_count,d=2,h=4,w=4,c=self.embedding_channels,heads=self.num_heads).unsqueeze(1)

            mh_v_u2l = rearrange(v_u2l, 'r (p1 p2 p3) (b d h w c heads) -> (r d h w) (b c heads) (p1 p2 p3)',   #(r d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                              r=sample_count,p1=2,p2=2,p3=2,b=sample_count,d=2,h=4,w=4,c=self.embedding_channels,heads=self.num_heads).unsqueeze(1)




            self_attn_u2l = torch.matmul(mh_q_u2l, mh_k_u2l)
            #

            self_attn_u2l = self.attn_dropout(self.softmax(self.psi(self_attn_u2l)))





            self_attn_u2l = torch.matmul(self_attn_u2l, mh_v_u2l)

            self_attn_u2l = rearrange(self_attn_u2l.squeeze(1),
                                      '(b d h w) (c heads) (p1 p2 p3) -> b (d p1 h p2 w p3) (c heads)',
                                      p1=2, p2=2, p3=2, b=sample_count, d=2, h=4, w=4, c=self.embedding_channels,
                                      heads=self.num_heads)
            out_u2l = self.out(self_attn_u2l) #(b/2,hw,embedding_channels)
            out_u2l = self.proj_dropout(out_u2l) #(b/2,hw,embedding_channels)




            q_l2u = self.q(emb_l) #(b/2,dhw,embedding_channels * self.num_heads)
            k_l2u = self.k(emb_u.detach()) #(b/2,dhw,embedding_channels * self.num_heads) 2,256,1024
            v_l2u = self.v(emb_u.detach()) #(b/2,dhw,embedding_channels * self.num_heads)

            k_l2u = rearrange(k_l2u, 'b n c -> n (b c)')  # (p1 p2 p3) (b/2 d/p1 h/p2 w/p3 c num_heads)
            v_l2u = rearrange(v_l2u, 'b n c -> n (b c)')  # (p1 p2 p3) (b/2 d/p1 h/p2 w/p3 c num_heads)

            k_l2u = repeat(k_l2u, 'n bc -> r n bc', r=sample_count)  # (sample_count, ppp, sample_count * d' * h' * w' * embedding_channels * num_heads)
            v_l2u = repeat(v_l2u, 'n bc -> r n bc', r=sample_count)

            # (b/2,self.num_head,c*(dhw/p/p/p),ppp)     (r d h w)(p1 p2 p3) (b c heads)

            # (2,1,embedding_channels * self.num_heads,hw)
            mh_q_l2u = rearrange(q_l2u, '(b d h w) (p1 p2 p3) (c heads) -> (b d h w) (c heads) (p1 p2 p3)',
                                 # (b d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                                 p1=2, p2=2, p3=2, b=sample_count, d=2, h=4, w=4, c=self.embedding_channels,
                                 heads=self.num_heads).unsqueeze(1)

            mh_k_l2u = rearrange(k_l2u, 'r (p1 p2 p3) (b d h w c heads) -> (r d h w)(p1 p2 p3)(b c heads) ',
                                 # (r d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                                 r=sample_count, p1=2, p2=2, p3=2, b=sample_count, d=2, h=4, w=4, c=self.embedding_channels,
                                 heads=self.num_heads).unsqueeze(1)

            mh_v_l2u = rearrange(v_l2u, 'r (p1 p2 p3) (b d h w c heads) -> (r d h w) (b c heads) (p1 p2 p3)',
                                 # (r d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                                 r=sample_count, p1=2, p2=2, p3=2, b=sample_count, d=2, h=4, w=4, c=self.embedding_channels,
                                 heads=self.num_heads).unsqueeze(1)

            self_attn_l2u = torch.matmul(mh_q_l2u, mh_k_l2u)
            #

            self_attn_l2u = self.attn_dropout(self.softmax(self.psi(self_attn_l2u)))

            self_attn_l2u = torch.matmul(self_attn_l2u, mh_v_l2u)

            self_attn_l2u = rearrange(self_attn_l2u.squeeze(1),
                                      '(b d h w) (c heads) (p1 p2 p3) -> b (d p1 h p2 w p3) (c heads)',
                                      p1=2, p2=2, p3=2, b=sample_count, d=2, h=4, w=4, c=self.embedding_channels,
                                      heads=self.num_heads)
            out_l2u = self.out(self_attn_l2u)  # (b/2,hw,embedding_channels)
            out_l2u = self.proj_dropout(out_l2u)  # (b/2,hw,embedding_channels)

            out = torch.cat([out_l2u, out_u2l], dim=0)
            return out
        if pred_type=="unlabeled":
            emb_l, emb_u = torch.split(emb, emb.size(0) // 2, dim=0)
            _, N, C = emb_u.size()  # (b/2 d/p1 h/p2 w/p3) (p1 p2 p3) c

            # 在不同通道的相同位置做注意力

            q = self.q(emb)  # (b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads) 64,8,1024

            k = self.k(emb)  # (b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads)
            v = self.v(emb)  # (b/2 d/p1 h/p2 w/p3) (p1 p2 p3) (c num_heads)

            batch_size = q.size(0)

            # (2,1,embedding_channels * self.num_heads,hw)
            mh_q = rearrange(q, '(b d h w) (p1 p2 p3) (c heads) -> (b d h w) heads c (p1 p2 p3)',
                             # (2 d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                             p1=2, p2=2, p3=2, d=2, h=4, w=4, c=self.embedding_channels, heads=self.num_heads)

            mh_k = rearrange(k, '(b d h w) (p1 p2 p3) (  c heads) -> (b d h w) heads (p1 p2 p3) c',
                             # (2 d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                             p1=2, p2=2, p3=2, d=2, h=4, w=4, c=self.embedding_channels, heads=self.num_heads)

            mh_v = rearrange(v, '(b d h w) (p1 p2 p3) (  c heads) -> (b d h w) heads c (p1 p2 p3)',
                             # (2 d/p1 d/p2 d/p3) 1 (embedding_channels * self.num_heads) (p1,p2,p3)
                             p1=2, p2=2, p3=2, d=2, h=4, w=4, c=self.embedding_channels, heads=self.num_heads)

            self_attn = torch.matmul(mh_q, mh_k)

            #

            self_attn = self.attn_dropout(self.softmax(self.psi(self_attn)))

            self_attn = torch.matmul(self_attn, mh_v)

            self_attn = rearrange(self_attn.squeeze(1),
                                  '(b d h w) heads c (p1 p2 p3) -> b (d p1 h p2 w p3) (c heads)',
                                  p1=2, p2=2, p3=2, d=2, h=4, w=4, c=self.embedding_channels,
                                  heads=self.num_heads)
            out = self.out(self_attn)  # (b/2,hw,embedding_channels)

            return out


class Cross_Attention_Local_Block(nn.Module):
    def __init__(self, num_heads, embedding_channels,
                 attention_dropout_rate,):
        super().__init__()
        self.token_learner = TokenLearner_Local(img_size=(4,8,8), patch_size=(2,2,2), in_chans=1, embed_dim=8)
        self.attn_norm = LayerNorm(embedding_channels, eps=1e-6)
        self.attn = Cross_Attention_Local(num_heads, embedding_channels, attention_dropout_rate)
        self.ffn_norm = LayerNorm(embedding_channels, eps=1e-6)
        self.map_out = nn.Sequential(nn.Conv3d(embedding_channels, embedding_channels, kernel_size=1, padding=0),
                                     nn.GELU())
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x,pred_type):
        if not self.training:  # 推理模式
            x = torch.cat((x, x))

        b, c, d, h, w = x.shape
        x = x.contiguous().view(b * c, d, h, w).unsqueeze(1)  # bc,1,d,h,w
        x = self.token_learner(x)  # bc,dhw/p1p2p3,p1p2p3  不同通道的相同位置进行注意力   b(dhw/p1p2p3),p1p2p3,c


        res = rearrange(x, '(b c)  (d h w)(p1 p2 p3) -> b (d p1 h p2 w p3) c', b=b, c=c, d=2, h=4, w=4,p1=2,p2=2,p3=2)



        x = rearrange(x, '(b c) (d h w) (p1 p2 p3) -> (b d h w) (p1 p2 p3) c', b=b, c=c, d=2, h=4,w=4, p1=2, p2=2, p3=2)  # b,


        x = self.attn_norm(x)
        x = self.attn(x,pred_type)

        x = x + res  # residual

        x = self.ffn_norm(x)

        B, n_patch, hidden = x.size()  # 4, 256, 512

        x = x.permute(0, 2, 1).contiguous().view(B, hidden, d, h, w)
        x = self.map_out(x)

        if not self.training:  # 推理模式
            x = torch.split(x, x.size(0) // 2, dim=0)[0]

        return x

class skcdf_unet(nn.Module):
    def __init__(self, n_channels, n_classes, n_filters=16, normalization='batchnorm', has_dropout=True, num_heads=2):
        super().__init__()
        if n_filters <= 0:
            raise ValueError('n_filters must be positive')
        self.params = {
            'in_chns': n_channels,
            'feature_chns': [n_filters, n_filters * 2, n_filters * 4, n_filters * 8, n_filters * 16],
            'class_num': n_classes,
            'normalization': normalization,
            'has_dropout': has_dropout,
        }
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_filters = n_filters
        self.normalization = normalization
        self.has_dropout = has_dropout
        self.num_heads = num_heads
        self.encoder = SKCDFEncoder(self.params)
        self.decoder_l = SKCDFBranch(self.params)
        self.decoder_u = SKCDFBranch(self.params)
        self.cross_attention_local = Cross_Attention_Local_Block(
            num_heads=num_heads,
            embedding_channels=n_filters * 16,
            attention_dropout_rate=0.1,
        )
        self.cross_attention_global = Cross_Attention_Global_Block(
            num_heads=num_heads,
            embedding_channels=n_filters * 16,
            attention_dropout_rate=0.1,
        )

    def forward(self, inputs, pred_type='labeled', feature_need=False):
        features = self.encoder(inputs)
        conv1, conv2, conv3, conv4, center = features
        center = self.cross_attention_local(center, pred_type)
        center = self.cross_attention_global(center, pred_type)
        features = [conv1, conv2, conv3, conv4, center]
        if pred_type == 'labeled':
            return self.decoder_l(features, feature_need=feature_need)
        if pred_type == 'unlabeled':
            return self.decoder_u(features, feature_need=feature_need)
        raise ValueError(f'Unsupported pred_type: {pred_type}')
    
class unet_3d_skcdf_branch(nn.Module):
    def __init__(self, params):
        super(unet_3d_skcdf_branch, self).__init__()
        self.params = params
        self.decoder = Decoder_wtcls(self.params)
        self.out_conv9 = nn.Conv3d(self.params['feature_chns'][0], self.params['class_num'], kernel_size=1)
        self.out_conv9_abc = nn.Conv3d(self.params['feature_chns'][0], self.params['class_num'], kernel_size=1)
        init_weights(self.out_conv9, init_type='kaiming')
        init_weights(self.out_conv9_abc, init_type='kaiming')

    def forward(self, features, feature_need=False):
        feature_final = self.decoder(features)
        logits = self.out_conv9(feature_final)
        aux_logits = self.out_conv9_abc(feature_final)
        if feature_need:
            return logits, aux_logits, feature_final
        return logits, aux_logits


class unet_3d_skcdf(nn.Module):
    def __init__(self, in_chns, class_num, num_heads=2, has_dropout=True):
        super(unet_3d_skcdf, self).__init__()
        self.params = {'in_chns': in_chns,
                       'is_batchnorm': True,
                       'feature_scale': 4,
                       'feature_chns': [16, 32, 64, 128, 256],
                       'class_num': class_num,
                       'bilinear': False,
                       'acti_func': 'relu'}
        self.in_chns = in_chns
        self.class_num = class_num
        self.num_heads = num_heads
        self.encoder = Encoder(self.params)
        self.decoder_l = unet_3d_skcdf_branch(self.params)
        self.decoder_u = unet_3d_skcdf_branch(self.params)
        self.center_dropout = nn.Dropout(p=0.3) if has_dropout else nn.Identity()
        self.cross_attention_local = Cross_Attention_Local_Block(
            num_heads=num_heads,
            embedding_channels=self.params['feature_chns'][4],
            attention_dropout_rate=0.1,
        )
        self.cross_attention_global = Cross_Attention_Global_Block(
            num_heads=num_heads,
            embedding_channels=self.params['feature_chns'][4],
            attention_dropout_rate=0.1,
        )

    def forward(self, inputs, pred_type='labeled', feature_need=False):
        features = self.encoder(inputs)
        conv1, conv2, conv3, conv4, center = features
        center = self.center_dropout(center)
        center = self.cross_attention_local(center, pred_type)
        center = self.cross_attention_global(center, pred_type)
        features = [conv1, conv2, conv3, conv4, center]
        if pred_type == 'labeled':
            return self.decoder_l(features, feature_need=feature_need)
        if pred_type == 'unlabeled':
            return self.decoder_u(features, feature_need=feature_need)
        raise ValueError(f'Unsupported pred_type: {pred_type}')

class Projector(nn.Module):
    def __init__(self, in_chns, hidden_chns, out_num):
        super(Projector, self).__init__()
        self.projector = nn.Sequential(
            nn.Conv3d(in_chns, hidden_chns, kernel_size=1),
            nn.GroupNorm(num_groups=4, num_channels=hidden_chns), 
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_chns, out_num, kernel_size=1))
    
    def forward(self, inputs):
        projects = self.projector(inputs)
        
        return projects

class Decoder(nn.Module):
    def __init__(self, params, in_channels=3, is_batchnorm=True):
        super(Decoder, self).__init__()
        # self.is_batchnorm = is_batchnorm 
        self.params = params
        self.is_batchnorm = self.params['is_batchnorm']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        # upsampling
        self.up_concat4 = UnetUp3_CT(self.ft_chns[4], self.ft_chns[3], is_batchnorm)
        self.up_concat3 = UnetUp3_CT(self.ft_chns[3], self.ft_chns[2], is_batchnorm)
        self.up_concat2 = UnetUp3_CT(self.ft_chns[2], self.ft_chns[1], is_batchnorm)
        self.up_concat1 = UnetUp3_CT(self.ft_chns[1], self.ft_chns[0], is_batchnorm)

        # final conv (without any concat)
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Conv3d(self.params['feature_chns'][0], self.n_class, 1)


        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')
                
    def forward(self, features, deep=False, consist=False):
        conv1, conv2, conv3, conv4, center = features[:]
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2, deep=deep)
        out = self.classifier(up1)
        return out
    
class unet_3D_mt(nn.Module):
    def __init__(self, in_chns, class_num):
        super(unet_3D_mt, self).__init__()
        params = {'in_chns': in_chns,
                  'is_batchnorm': True,
                  'feature_scale': 4,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}
        self.encoder = Encoder(params)
        self.decoder = Decoder(params)
        self.binomial = torch.distributions.binomial.Binomial(probs=0.5)

    def forward(self, inputs, comp_drop=None, up1_s=False):
        features = self.encoder(inputs)
        if comp_drop:
            bs = features[0].shape[0]
            dropout_prob = 0.5
            num_kept = int(bs // 2 * (1 - dropout_prob))
            kept_indexes = torch.randperm(bs // 2)[:num_kept]
            for i in range(0, len(features)):   
                dim = features[i].shape[1]
                dropout_mask1 = self.binomial.sample((bs, dim)).cuda() * 2.0
                dropout_mask2 = 2.0 - dropout_mask1
                dropout_mask1[kept_indexes, :] = 1.0
                dropout_mask2[kept_indexes, :] = 1.0

                # # unimatch
                # dropout_mask = torch.cat((dropout_mask1, dropout_mask2))
                # features[i] = features[i] * dropout_mask.unsqueeze(2).unsqueeze(3).unsqueeze(4)
                features[i] = features[i] * dropout_mask1.unsqueeze(2).unsqueeze(3).unsqueeze(4)
            
            out, up1 = self.decoder(features)
            return out
        
        out = self.decoder(features)
        
        if not up1_s:
            return out
        
        return out, up1

    @staticmethod
    def apply_argmax_softmax(pred):
        log_p = F.softmax(pred, dim=1)

        return log_p


class SemiMoHRouter(nn.Module):
    def __init__(self, feat_dim, num_heads, router_hidden=128, router_dropout=0.0, router_temperature=1.0):
        super().__init__()
        self.num_heads = num_heads
        self.router_temperature = router_temperature
        hidden = max(32, min(router_hidden, feat_dim // 2))
        layers = [nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True)]
        if router_dropout > 0.0:
            layers.append(nn.Dropout(router_dropout))
        layers.append(nn.Linear(hidden, num_heads))
        self.mlp = nn.Sequential(*layers)

    def forward(self, feat):
        pooled = F.adaptive_avg_pool3d(feat, 1).flatten(1)
        router_logits = self.mlp(pooled)
        gate = F.softmax(router_logits / self.router_temperature, dim=-1)
        return router_logits, gate


class SemiMoHHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, 3, padding=1),
            nn.InstanceNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, num_classes, 1),
        )

    def forward(self, feat):
        return self.head(feat)


class SemiMoHSegmentor(nn.Module):
    def __init__(self, base_model, num_classes, feat_dim, num_heads=4, top_k=2,
                 router_hidden=128, router_dropout=0.0, router_temperature=1.0):
        super().__init__()
        assert num_heads >= 2, f"num_heads must be >= 2, got {num_heads}"
        assert top_k >= 1, f"top_k must be >= 1, got {top_k}"
        assert top_k <= num_heads, f"top_k ({top_k}) must be <= num_heads ({num_heads})"
        assert router_temperature > 0, f"router_temperature must be > 0, got {router_temperature}"
        self.num_heads = num_heads
        self.top_k = min(top_k, num_heads)
        self.num_classes = num_classes
        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.heads = nn.ModuleList([
            SemiMoHHead(feat_dim, num_classes) for _ in range(num_heads)
        ])
        self.router = SemiMoHRouter(
            feat_dim, num_heads,
            router_hidden=router_hidden,
            router_dropout=router_dropout,
            router_temperature=router_temperature,
        )

    def forward(self, inputs, return_dict=False):
        features = self.encoder(inputs)
        feat = self.decoder(features)
        router_logits, gate = self.router(feat)
        topk_val, topk_idx = torch.topk(gate, k=self.top_k, dim=-1)
        topk_weight = topk_val / (topk_val.sum(dim=-1, keepdim=True) + 1e-6)
        B = feat.shape[0]
        all_logits = torch.stack([h(feat) for h in self.heads], dim=1)
        C = all_logits.shape[2]
        spatial = all_logits.shape[3:]
        idx_expanded = topk_idx[:, :, None, None, None, None].expand(-1, -1, C, *spatial)
        selected_logits = torch.gather(all_logits, dim=1, index=idx_expanded)
        mixed_logits = (selected_logits * topk_weight[:, :, None, None, None, None]).sum(dim=1)
        if return_dict:
            return {
                "logits": mixed_logits,
                "all_logits": all_logits,
                "router_logits": router_logits,
                "gate": gate,
                "topk_idx": topk_idx,
                "topk_weight": topk_weight,
            }
        return mixed_logits


# ===== SemiFusion: pseudo condition builders + FusionReconUNet =====

def _sparsemax(logits, dim=-1):
    """Euclidean projection onto the probability simplex (sparsemax)."""
    logits_moved = logits.transpose(dim, -1)
    original_shape = logits_moved.shape
    flat = logits_moved.reshape(-1, original_shape[-1])
    sorted_logits, _ = torch.sort(flat, dim=-1, descending=True)
    cumsum = torch.cumsum(sorted_logits, dim=-1)
    k = torch.arange(1, flat.shape[-1] + 1, device=logits.device, dtype=logits.dtype)
    k = k.unsqueeze(0)
    bound = (sorted_logits * k - cumsum + 1) > 0
    k_max = bound.sum(dim=-1, keepdim=True)
    k_max = k_max.clamp(min=1)
    tau = (cumsum.gather(-1, (k_max - 1).clamp(min=0)) - 1) / k_max
    out = torch.clamp(flat - tau, min=0)
    out = out.reshape(original_shape).transpose(dim, -1)
    return out


def _entmax15_iter(logits, dim=-1, n_iter=50):
    """entmax with alpha=1.5 via iterative algorithm (Peters et al. 2019)."""
    d = logits.shape[dim]
    logits_moved = logits.transpose(dim, -1)
    original_shape = logits_moved.shape
    flat = logits_moved.reshape(-1, d).double()
    alpha = 1.5
    omega = torch.ones_like(flat) / d
    for _ in range(n_iter):
        scaled = flat / (omega + 1e-9)
        scaled = scaled.clamp(min=-30, max=30)
        p = torch.softmax(scaled, dim=-1)
        omega = omega * (alpha * p).clamp(min=1e-12) ** (alpha - 1)
        omega = omega / omega.sum(dim=-1, keepdim=True)
    scaled = flat / (omega + 1e-9)
    scaled = scaled.clamp(min=-30, max=30)
    p = torch.softmax(scaled, dim=-1)
    p = torch.clamp(p, min=0)
    p = p / p.sum(dim=-1, keepdim=True)
    p = p.float()
    out = p.reshape(original_shape).transpose(dim, -1)
    return out


def build_pseudo_condition(logits, mode='st_softmax', tau=0.5,
                           gumbel_hard=True, entmax_alpha=1.5,
                           entmax_n_iter=50):
    """Convert segmentation logits into a differentiable pseudo condition.

    Args:
        logits: [B, C, D, H, W] segmentation logits.
        mode: one of 'temperature', 'st_softmax', 'gumbel', 'sparsemax', 'entmax'.
        tau: temperature for softmax-based modes.
        gumbel_hard: if True and mode='gumbel', use hard Gumbel-Softmax (ST).
        entmax_alpha: alpha for entmax (1.0->softmax, 2.0->sparsemax).
        entmax_n_iter: iterations for entmax optimization.

    Returns:
        [B, C, D, H, W] pseudo condition tensor.
    """
    C = logits.shape[1]
    if mode == 'temperature':
        return torch.softmax(logits / max(tau, 1e-8), dim=1)
    elif mode == 'st_softmax':
        soft = torch.softmax(logits / max(tau, 1e-8), dim=1)
        hard_idx = logits.argmax(dim=1, keepdim=True)
        hard = torch.zeros_like(logits).scatter_(1, hard_idx, 1.0)
        return hard + soft - soft.detach()
    elif mode == 'gumbel':
        if logits.dim() != 5:
            raise ValueError(f"Expected 5D logits, got {logits.dim()}D")
        B, _, D, H, W = logits.shape
        perm = logits.permute(0, 2, 3, 4, 1).reshape(-1, C)
        out = F.gumbel_softmax(perm / max(tau, 1e-8), tau=1.0, hard=gumbel_hard, dim=-1)
        out = out.reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)
        if gumbel_hard:
            soft = torch.softmax(logits / max(tau, 1e-8), dim=1)
            out = out + soft - soft.detach()
        return out
    elif mode == 'sparsemax':
        return _sparsemax(logits, dim=1)
    elif mode == 'entmax':
        if abs(entmax_alpha - 1.5) < 1e-6:
            return _entmax15_iter(logits, dim=1, n_iter=entmax_n_iter)
        elif abs(entmax_alpha - 2.0) < 1e-6:
            return _sparsemax(logits, dim=1)
        else:
            return torch.softmax(logits / max(tau, 1e-8), dim=1)
    else:
        raise ValueError(f"Unknown pseudo_mode: {mode}")


class FusionReconUNet(nn.Module):
    """Lightweight 3D UNet for SemiFusion image reconstruction.

    Takes concat(pseudo_condition, noise) as input and reconstructs the image.
    """

    def __init__(self, in_channels, out_channels=1, base_channels=32, depth=2):
        super().__init__()
        self.depth = depth
        chs = [base_channels * (2 ** i) for i in range(depth + 1)]

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for i in range(depth):
            self.encoders.append(UnetConv3(prev_ch, chs[i], True,
                                           kernel_size=(3, 3, 3), padding_size=(1, 1, 1)))
            self.pools.append(nn.MaxPool3d(kernel_size=(2, 2, 2)))
            prev_ch = chs[i]
        self.bottleneck = UnetConv3(prev_ch, chs[depth], True,
                                    kernel_size=(3, 3, 3), padding_size=(1, 1, 1))

        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.decoders.append(UnetUp3_CT(chs[i + 1], chs[i], True))

        self.final = nn.Conv3d(chs[0], out_channels, 1)
        for m in self.final.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')

    def forward(self, x):
        skips = []
        for i in range(self.depth):
            x = self.encoders[i](x)
            skips.append(x)
            x = self.pools[i](x)
        x = self.bottleneck(x)
        for i in range(self.depth - 1, -1, -1):
            x = self.decoders[self.depth - 1 - i](skips[i], x)
        return self.final(x)
