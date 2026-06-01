import numpy as np

def linear_least_squares(X, y, use_bias=True):
    """
    Solve for theta (θ) using the normal equation method for linear least squares.

    Inputs:
    X: 2D numpy array (each row represents a sample, and each column represents a parameter).
    y: 1D numpy array of target values.
    use_bias: Boolean, if True adds a bias term to the model, otherwise no bias term is used.

    Returns:
    theta: 1D numpy array of coefficients (θ).
    """

    ### YOUR CODE GOES HERE
    
    if use_bias == False:
        # θ = (XᵀX)⁻¹Xᵀy
        theta = np.linalg.pinv(X.T @ X) @ X.T @ y
    elif use_bias == True:
        # Add a column of ones to X to account for the bias
        X_bias = np.hstack((np.ones((X.shape[0], 1)), X))
        theta = np.linalg.pinv(X_bias.T @ X_bias) @ X_bias.T @ y
        
    ### YOUR CODE ENDS HERE

    return theta
