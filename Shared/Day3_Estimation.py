import numpy as np

def alpha_beta_update(
    p_hat: np.ndarray,
    v_hat: np.ndarray,
    z_meas: np.ndarray,
    dt: float = 0.1,
    alpha: float = 0.5,
    beta: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    # 1. Predict: p_pred = ...
    p_pred = p_hat + v_hat * dt
    # 2. Residual: r = ...
    r = z_meas - p_pred
    # 3. Update: p_new = ..., v_new = ...
    p_new = p_pred + alpha * r
    v_new = v_hat + beta * r / dt
    return p_new, v_new

p_new, v_new = alpha_beta_update(
    np.array([1.0, 0.0]),
    np.array([1.0, 0.0]),
    np.array([1.2, 0.0]),
    dt=0.1, alpha=0.5, beta=0.1,
)
print("p_new:", p_new)
print("v_new:", v_new)

# Tepat sekali! Hasilnya p_new: [1.15, 0.] dan v_new: [1.1, 0.]. Karena alpha = 0.5, filter membagi kepercayaan 50%–50% antara prediksi (1.10) dan sensor (1.20), se