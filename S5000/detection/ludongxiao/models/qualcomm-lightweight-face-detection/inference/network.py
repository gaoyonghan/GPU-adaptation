# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
"""The Qualcomm v0.68.0 FaceDetLite network with its published default architecture."""

import torch
from torch import nn

from layers import CBAModule, DetectModule, HeadModule, Mbv3SmallFast, UpModule


class FaceDetLite(nn.Module):
    def __init__(self):
        super().__init__()
        channels = 32
        self.bb = Mbv3SmallFast("relu", False, True)
        stride8_channels, stride16_channels = self.bb.uplayer_shape
        self.conv3 = CBAModule(self.bb.output_channels, channels, kernel_size=1, bias=False)
        self.connect1 = CBAModule(stride8_channels, channels, kernel_size=1)
        self.connect2 = CBAModule(stride16_channels, channels, kernel_size=1)
        self.up0 = UpModule(channels, channels, kernel_size=2, stride=2, mode="UCBA", act="relu")
        self.up1 = UpModule(channels, channels, kernel_size=2, stride=2, mode="UCBA", act="relu")
        self.detect = DetectModule(channels, act="relu")
        self.center = HeadModule(channels, 1, act="relu")
        self.box = HeadModule(channels, 4, act="relu")
        self.landmark = HeadModule(channels, 10, act="relu")
        # The original state dictionary includes this layer. The inference graph does not use it.
        self.bridge = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)

    def forward(self, image):
        stride8, stride16, stride32 = self.bb((image - 0.442) / 0.280)
        features32 = self.conv3(stride32)
        features16 = self.up0(features32) + self.connect2(stride16)
        features8 = self.up1(features16) + self.connect1(stride8)
        features = self.detect(features8)
        return self.center(features), self.box(features), self.landmark(features)


def load_model(weights, device):
    model = FaceDetLite()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)
