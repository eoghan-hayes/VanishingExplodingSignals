import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class NeuralNetwork(nn.Module):
    """
    Fully connected feedforward network for studying variance propagation.

    Computes h⁽ˡ⁾ = σ(W⁽ˡ⁾ h⁽ˡ⁻¹⁾ + b⁽ˡ⁾) for l = 1, …, L, with h⁽⁰⁾ = x,
    followed by a linear readout to the logits.

    Parameters
    ----------
    depth : int
        Number of hidden layers L.
    width : int
        Number of neurons in each hidden layer.
    activation : callable
        Elementwise activation function σ, e.g. `torch.tanh`.
    weight_init : callable
        Function that fills a layer's weight tensor of shape (n_out, n_in)
        in place, e.g. `nn.init.xavier_normal_`. Applied to every layer,
        including the readout.
    bias_init : callable
        Function that fills a layer's 1-D bias tensor in place, e.g. `nn.init.zeros_`.
    d_in : int
        Input dimension (784 for flattened MNIST).
    d_out : int
        Number of outputs (10 for MNIST).

    Attributes
    ----------
    layers : nn.ModuleList
        Hidden linear layers W⁽¹⁾, …, W⁽ᴸ⁾.
    out : nn.Linear
        Readout layer mapping h⁽ᴸ⁾ to the logits.
    h : list of torch.Tensor
        Activations h⁽¹⁾, …, h⁽ᴸ⁾ from the last forward pass, each of shape
        (batch, width). After `loss.backward()`, `h[l-1].grad` holds ∂L/∂h⁽ˡ⁾.
        Empty until the first call.
    z: list of torch.Tensor
        Pre-activations z⁽¹⁾, …, z⁽ᴸ⁾ from the last forward pass, each of shape
        (batch, width). Empty until the first call.
    """

    def __init__(self, depth, width, activation, weight_init, bias_init, d_in, d_out):
        super().__init__()

        # Create a list of layer widths
        sizes = [d_in] + [width] * depth                                    

        self.h = [] # Container for activation values
        self.z = [] # Container for pre-activation values

        # Create network layers 
        self.layers = nn.ModuleList(nn.Linear(sizes[i], sizes[i+1]) for i in range(depth))
        self.out = nn.Linear(sizes[-1], d_out)

        # Specify activation function
        self.activation = activation

        # Weight and bias initialisation
        with torch.no_grad():                        
            for layer in [*self.layers, self.out]:
                weight_init(layer.weight)
                bias_init(layer.bias)
     
    def forward(self, x):
        self.z, self.h = [], []
        h = x.flatten(1)                 

        for layer in self.layers:
            z = layer(h)         
            h = self.activation(z)           
            if h.requires_grad:
                z.retain_grad()
                h.retain_grad()
            self.z.append(z)
            self.h.append(h)

        out = self.out(h)                 
        if out.requires_grad:
            out.retain_grad()
        self.z.append(out)
        self.h.append(out)
        return out

    def measure(self, x, y):
        """Per-layer quantities from one forward/backward pass.

        Returns a dict of lists; entry l-1 is layer l (the last is the output layer).
            z     : z^(l), pre-activations                       (B, n_l)
            h     : h^(l) = φ(z^(l)), activations                (B, n_l)
            q     : q_l = (1/n_l) Σ_j (h_j^(l))², per sample     (B,)
            delta : δ^(l) = ∂ℓ/∂h^(l), per sample                (B, n_l)
        """
        self.zero_grad()
        with torch.enable_grad():
            F.cross_entropy(self(x), y, reduction="sum").backward()
        h = [hl.detach() for hl in self.h]
        return dict(
            z=[z.detach() for z in self.z],
            h=h,
            q=[(hl ** 2).mean(1) for hl in h],
            delta=[hl.grad for hl in self.h],
        )

    @staticmethod
    def gaussian_init(c):
        def init(w):
                n_in = w.shape[1]
                nn.init.normal_(w, mean=0.0, std=math.sqrt(c / n_in))
        return init
        