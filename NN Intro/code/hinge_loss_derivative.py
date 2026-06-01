import numpy as np

def hinge_loss_derivative(X, t, w):
    """
    Compute the derivative of the hinge loss function with respect to the weights (w).
    
    Parameters:
    X: numpy array of shape (n_samples, n_features), input features.
    t: numpy array of shape (n_samples,), true labels, expected to be -1 or 1.
    w: numpy array of shape (n_features,), current weights of the model.
    
    Returns:
    grad: The gradient of the hinge loss with respect to the weights, numpy array of shape (n_features,).
    """
    
    X = np.atleast_2d(X)
    t = np.atleast_1d(t)
    
    distances = 1 - t * (X @ w)  # shape (n_samples,)
    dw = np.zeros_like(w)
    
    for i, d in enumerate(distances):
        if d > 0:
            dw -= t[i] * X[i]
    
    dw /= len(t)
    return dw
