import torch
import torch.nn as nn


def bnn_forward_from_saved(x, w):
    def bn_apply(z, name):
        gamma = w[f'{name}.gamma']
        beta  = w[f'{name}.beta']
        mean  = w[f'{name}.mean']
        var   = w[f'{name}.var']
        eps   = w[f'{name}.eps']
        return gamma * (z - mean) / torch.sqrt(var + eps) + beta

    x = x.flatten(start_dim=1)
    h = x @ w['fc1.weight'].T
    h = torch.where(bn_apply(h, 'bn1') > 0, 1.0, -1.0)
    logits = h @ w['fc2.weight'].T
    return logits.argmax(dim=-1)


# Straight-Through Estimator (STE)
# Standard math cannot calculate derivatives for binary steps (1s and 0s)
# The STE allows PyTorch to "fake" the gradient during backpropagation
class Binarize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        # Convert all values to strictly -1 or 1
        out = input.sign()
        out[out == 0] = 1 
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        # Cancel gradients if the original input was too far outside [-1, 1]
        grad_input[input.abs() > 1] = 0
        return grad_input

def binarize(x):
    return Binarize.apply(x)

# Custom Binarized Linear Layer
# Use for the hidden layers of the BNN, where weights are forced to be binary during the forward pass
class BinarizedLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(BinarizedLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, input):
        # Force the weights to be binary right before doing the matrix math
        bin_weight = binarize(self.weight)
        return nn.functional.linear(input, bin_weight)


# BNN Architecture    
# Use for MNIST digit classification (28x28 grayscale images, 10 classes)
class SimpleBNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        # Block 1
        self.fc1 = BinarizedLinear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        # Block 2
        self.fc2 = BinarizedLinear(hidden_size, output_size)

    def forward(self, x):
        x = x.flatten(start_dim=1)            # flatten image
        x = binarize(self.bn1(self.fc1(x)))   # hidden 1
        x = self.fc2(x)                       # output logits
        return x


# Custom Input Binarization
# Use for the input images, converting gray pixels to strictly black (-1) or white (1)
class BinarizeImage(object):
    def __call__(self, tensor):
        threshold = 0.5 
        return torch.where(tensor > threshold, torch.tensor(1.0), torch.tensor(-1.0))