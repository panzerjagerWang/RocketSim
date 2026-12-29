"""Launch baseline vs. pitch-kick angle: python scripts/sweep_kick.py PRESET N ANGLE..."""
import sys
from rocketsim.tasks import make, evaluate
preset, n = sys.argv[1], int(sys.argv[2])
for ang in sys.argv[3:]:
    cfg = {"baseline": {"kick_angle_deg": float(ang)}} if ang != "auto" else None
    s = evaluate(make("launch", num_envs=n, seed=0, preset=preset, config=cfg), episodes=n, seed=0)["summary"]
    print(f"kick {ang:>5}: success {s['success_rate']:.2f}  perigee {s['mean_perigee_km']:.0f}  "
          f"apogee {s['mean_apogee_km']:.0f}  upper prop left {s['mean_upper_prop_left_kg']:.0f} kg  max-q {s['mean_max_q_kpa']:.1f} kPa", flush=True)
