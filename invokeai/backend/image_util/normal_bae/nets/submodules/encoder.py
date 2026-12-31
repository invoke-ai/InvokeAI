import torch
import torch.nn as nn
import torch.nn.functional as F

from .efficientnet_repo.geffnet import tf_efficientnet_b5_ap


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        basemodel = tf_efficientnet_b5_ap(pretrained=False)

        # Remove last layer
        print('Removing last two layers (global_pool & classifier).')
        basemodel.global_pool = nn.Identity()
        basemodel.classifier = nn.Identity()

        self.original_model = basemodel

    def forward(self, x):
        features = [x]
        for k, v in self.original_model._modules.items():
            if (k == 'blocks'):
                for ki, vi in v._modules.items():
                    features.append(vi(features[-1]))
            else:
                features.append(v(features[-1]))
        return features


