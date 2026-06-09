import torch
import numpy as np


class BNN:
    """A BNN in verifier-friendly form: binary weights + integer thresholds."""
    def __init__(self, weights_path):
        w = torch.load(weights_path)

        # Binary weight matrices, shape (out, in), values in {-1, +1}
        self.W1 = w['fc1.weight'].numpy().astype(int)
        self.W2 = w['fc2.weight'].numpy().astype(int)

        for W in [self.W1, self.W2]:
            assert set(np.unique(W).tolist()) <= {-1, 1}, "weights must be binary"

        # Transform BN1 into per-neuron integer thresholds for sign activation
        # After transformation: hidden neuron j is +1 iff popcount(agreements) >= t_j
        self.t1, self.flip1 = self._transform_bn_to_threshold(w, 'bn1', self.W1.shape[1])
    
    def get_input_size(self):
        return self.W1.shape[1]

    @staticmethod
    def _transform_bn_to_threshold(w, name, fan_in):
        """
        For each neuron, compute the integer agreement-count threshold t_j
        and the flip flag, such that:
          neuron fires (output = +1)  iff
            (flip_j is False and k_j >= t_j)  or
            (flip_j is True  and k_j <  t_j)
        """
        gamma = w[f'{name}.gamma'].numpy()
        beta  = w[f'{name}.beta'].numpy()
        mean  = w[f'{name}.mean'].numpy()
        var   = w[f'{name}.var'].numpy()
        eps   = w[f'{name}.eps']

        # Real-valued pre-activation threshold z*_j
        z_star = mean - beta * np.sqrt(var + eps) / gamma

        # Convert pre-activation threshold to agreement-count threshold
        # The agreement count k_j is related to the pre-activation z_j by:
        #   z_j = 2 * k_j - fan_in
        # So the threshold condition z_j > z*_j translates to:
        #   2 * k_j - fan_in > z*_j
        #   k_j > (fan_in + z*_j) / 2
        k_threshold_real = (fan_in + z_star) / 2.0

        # Flip flag for neurons where gamma < 0 (inequality direction reverses)
        flip = gamma < 0

        # gamma > 0 (flip=False): need k > k*  → t = floor(k*) + 1
        # gamma < 0 (flip=True):  need k < k*  → t = ceil(k*)
        t = np.where(flip,
                     np.ceil(k_threshold_real).astype(int),
                     np.floor(k_threshold_real).astype(int) + 1)

        return t, flip

    @staticmethod
    def _transform_bn_to_affine(w, name):
        """
        For the output layer, return per-class (alpha, beta_shift) such that
        BN(z) = alpha * z + beta_shift, where z is the pre-activation popcount expression.
        """
        gamma = w[f'{name}.gamma'].numpy()
        beta  = w[f'{name}.beta'].numpy()
        mean  = w[f'{name}.mean'].numpy()
        var   = w[f'{name}.var'].numpy()
        eps   = w[f'{name}.eps']

        # BN(z) = gamma/sqrt(var+eps) * (z - mean) + beta
        #       = alpha * z + (beta - alpha * mean)
        alpha = gamma / np.sqrt(var + eps)
        beta_shift = beta - alpha * mean
        return alpha, beta_shift

    def forward(self, x):
        """
        x: 1D array of length 784, entries in {-1, +1}.
        Returns: predicted class (int).
        """
        x = np.asarray(x).astype(int)

        # Hidden layer 1
        agree1 = (self.W1 == x[None, :]).sum(axis=1)
        h1 = self._apply_threshold(agree1, self.t1, self.flip1)

        # Output layer
        logits = self.W2 @ h1
        return int(np.argmax(logits))

    @staticmethod
    def _apply_threshold(k, t, flip):
        """
        k: agreement count (integer), t: threshold, flip: boolean flag.
        Returns +1 if (flip is False and k >= t) or (flip is True and k < t), else -1.
        """
        fires = np.where(flip, k < t, k >= t)
        return np.where(fires, 1, -1)