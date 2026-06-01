import numpy as np
from hinge_loss_derivative import hinge_loss_derivative

def gradient_descent(X, t, learning_rate=0.01, iterations=1000):
    """
    Perform gradient descent to minimize the hinge loss, with a simple progress bar.
    
    Parameters:
    X: numpy array of shape (n_samples, n_features), input features.
    t: numpy array of shape (n_samples,), true labels, expected to be -1 or 1.
    learning_rate: float, the step size at each iteration.
    iterations: int, the number of iterations to run gradient descent.
    
    Returns:
    w: Optimized weights, numpy array of shape (n_features,).
    """
    
    X = np.atleast_2d(X)
    t = np.atleast_1d(t)
    w = np.zeros(X.shape[1])  # (1,)

    for _ in range(iterations):
        grad = hinge_loss_derivative(X, t, w)
        w -= learning_rate * grad

    return w