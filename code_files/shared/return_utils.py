import numpy as np

def compute_param_changes(data, h=1):
    """
    Computes the h-day forward returns/changes for eSSVI parameters.
    For positive parameters (theta, psi), it computes percentage changes:
        (theta_{t+h} - theta_t) / theta_t
    For correlation parameters (rho), it computes absolute changes:
        rho_{t+h} - rho_t
    
    Args:
        data (np.ndarray): Shape (N, 21) of original parameter values.
        h (int): Forecast horizon.
        
    Returns:
        np.ndarray: Shape (N - h, 21) of changes.
    """
    N, D = data.shape
    changes = np.zeros((N - h, D))
    
    for j in range(7):
        # theta (col 3j) and psi (col 3j+1) - percentage change
        changes[:, 3*j] = (data[h:, 3*j] - data[:-h, 3*j]) / (data[:-h, 3*j] + 1e-15)
        changes[:, 3*j + 1] = (data[h:, 3*j + 1] - data[:-h, 3*j + 1]) / (data[:-h, 3*j + 1] + 1e-15)
        
        # rho (col 3j+2) - absolute change
        changes[:, 3*j + 2] = data[h:, 3*j + 2] - data[:-h, 3*j + 2]
        
    return changes

def reconstruct_parameters(data_base, changes, h=1):
    """
    Reconstructs the parameters at t+h from base parameters at t and changes.
    For positive parameters:
        theta_{t+h} = theta_t * (1 + change)
    For correlation parameters:
        rho_{t+h} = rho_t + change
        
    Args:
        data_base (np.ndarray): Shape (M, 21), parameter values at time t.
        changes (np.ndarray): Shape (M, 21), predicted changes from t to t+h.
        
    Returns:
        np.ndarray: Shape (M, 21), reconstructed parameter values at t+h.
    """
    reconstructed = np.zeros_like(data_base)
    
    for j in range(7):
        # theta and psi
        reconstructed[:, 3*j] = data_base[:, 3*j] * (1.0 + changes[:, 3*j])
        reconstructed[:, 3*j + 1] = data_base[:, 3*j + 1] * (1.0 + changes[:, 3*j + 1])
        
        # rho
        reconstructed[:, 3*j + 2] = data_base[:, 3*j + 2] + changes[:, 3*j + 2]
        
    return reconstructed
