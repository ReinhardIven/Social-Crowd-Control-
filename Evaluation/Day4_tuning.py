import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Shared.mujoco_crowd_env import run_episode
# tuning             
seeds = [0, 1, 2, 3, 4]
A_list = [3.0, 5.0, 7.0]
B_list = [0.4, 0.6, 0.8]

for A in A_list:
    for B in B_list:
        results = [run_episode(num_humans=6, seed=s, A_rep=A, B_rep=B) for s in seeds]
        # Lengkapi perhitungan rata-rata dari list `results`:
        # 1. sr = persentase r["success"] == True (0.0 sampai 1.0)
        sr = sum(1 for r in results if r["success"] == True) / len(results)
        # 2. avg_dr = rata-rata r["discomfort_rate"]
        avg_dr = sum(r["discomfort_rate"] for r in results) / len(results)
        # 3. avg_t = rata-rata r["nav_time"] (khusus yang sukses, atau semua jika 0 sukses)
        successful_results = [r for r in results if r["success"] == True]
        if successful_results:
            avg_t = sum(r["nav_time"] for r in successful_results) / len(successful_results)
        else:
            avg_t = 0
        print(f"A={A:.1f}, B={B:.1f} | SR={sr*100:5.1f}% | T={avg_t:5.2f}s | DR={avg_dr:.3f}")