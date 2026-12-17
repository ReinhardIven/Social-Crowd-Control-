"""Fungsi Reward SARL (Hari 5 - ditulis oleh user)."""


def compute_sarl_reward(
    dist_prev: float,
    dist_curr: float,
    min_clearance: float,
    goal_radius: float = 0.20,
    comfort_dist: float = 0.25,
) -> tuple[float, bool]:
    """Mengembalikan (reward, done) untuk 1 langkah SARL."""
    if min_clearance < 0.0:
        return -1.0, True

    if dist_curr < goal_radius:
        return +1.0, True

    reward = 0.05 * (dist_prev - dist_curr)

    if min_clearance < comfort_dist:
        reward -= 0.1 * (comfort_dist - min_clearance)

    return float(reward), False


if __name__ == "__main__":
    print("Tabrakan :", compute_sarl_reward(2.0, 1.9, -0.02))
    print("Goal     :", compute_sarl_reward(0.25, 0.18, 0.50))
    print("Mepet    :", compute_sarl_reward(2.0, 1.9, 0.10))
