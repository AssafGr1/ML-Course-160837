import numpy as np

def threshold(y):
    '''
    Activation function for a neural network
    
    y = Wx + b
    Computes the threshold of a vector y
    Threshold: 0 for y < 0 and 1 for y > 0
    '''


def relu(y):
    '''
    ReLU activation function (Rectified Linear Unit).
    
    Parameters:
    - y: input array (any shape)
    
    Returns:
    - r: element-wise maximum between input and 0 (same shape as y)
    '''



def softmax(y):
    '''
    Softmax activation function (for multi-class classification).
    
    Parameters:
    - y: 2D array of shape (num_classes, batch_size), raw scores ("logits")
    
    Returns:
    - out: same shape, each column normalized to sum to 1 (probability distribution)
    '''


def forward_propagation(X, W1, W2, W3, b1, b2, b3):
    '''
    Computes the forward pass of a 3-layer neural network:
    Input → ReLU → ReLU → Softmax
    
    Parameters:
    - X: input data of shape (batch_size, input_dim)
    - W1, W2, W3: weight matrices
    - b1, b2, b3: bias vectors
    
    Returns:
    - z1, z2, z3: pre-activation values (for backpropagation)
    - a1, a2: hidden layer outputs (after ReLU)
    - output: softmax probabilities (shape: output_dim x batch_size)
    '''
    # Forward pass
    # first layer

    
    # second layer

    
    # output layer

    
    # softmax: Output activation function (for classification)

    return output, a1, a2, z1, z2, z3


