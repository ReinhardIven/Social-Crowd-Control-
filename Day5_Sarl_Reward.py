"""Fungsi Reward SARL (Hari 5 - safety-first dengan time penalty & buffer proaktif)."""


def compute_sarl_reward(
    dist_prev: float,
    dist_curr: float,
    min_clearance: float,
    goal_radius: float = 0.20,
    comfort_dist: float = 0.25,
    step_penalty: float = 0.004,
) -> tuple[float, bool]:
    """Mengembalikan (reward, done) untuk 1 langkah SARL (dt = 0.15 s).

    Penalti tabrakan (-2.0) dan ruang nyaman kuat menjaga margin aman, sementara
    step_penalty mencegah robot berputar/kabur atau freezing.
    """
    if min_clearance < 0.0:
        return -2.0, True

    if dist_curr < goal_radius:
        return +1.0, True

    reward = 0.08 * (dist_prev - dist_curr) - step_penalty

    if min_clearance < comfort_dist:
        reward -= 1.20 * (comfort_dist - min_clearance)
    elif min_clearance < 0.45:
        reward -= 0.18 * (0.45 - min_clearance)

    return float(reward), False


if __name__ == "__main__":
    print("Tabrakan :", compute_sarl_reward(2.0, 1.9, -0.02))
    print("Goal     :", compute_sarl_reward(0.25, 0.18, 0.50))
    print("Mepet    :", compute_sarl_reward(2.0, 1.9, 0.10))
    print("Buffer   :", compute_sarl_reward(2.0, 1.9, 0.35))
    print("Diam     :", compute_sarl_reward(2.0, 2.0, 0.80))
