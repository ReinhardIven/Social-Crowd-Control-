# Memodelkan Crowd 
import numpy as np

def compute_repulsion(
    pos_i: np.ndarray,
    pos_j: np.ndarray,
    r_i: float = 0.3,
    r_j: float = 0.3,
    A: float = 2.0,
    B: float = 0.3,
) -> np.ndarray:
    # 1. Hitung vektor selisih diff = pos_i - pos_j
    diff = pos_i - pos_j
    # 2. Hitung jarak d = max(float(np.linalg.norm(diff)), 1e-4)
    d = max(float(np.linalg.norm(diff)), 1e-4)
    # 3. Hitung vektor satuan n = diff / d
    n = diff / d
    # 4. Hitung besar gaya mag = A * np.exp(((r_i + r_j) - d) / B)
    mag = A * np.exp(((r_i + r_j) - d) / B)
    # 5. Kembalikan vektor gaya mag * n
    return mag * n


# Kasus satu manusia i di (0.0, 0.0) dan manusia j di (1.0, 0.0)
pos_i = np.array([0.0, 0.0])
pos_j = np.array([1.0, 0.0])

# force = compute_repulsion(pos_i, pos_j)
# print(force)

