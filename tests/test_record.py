# SPDX-License-Identifier: BSD-3-Clause
"""Webcast timeline extracted from recorded frames."""
from rocketsim.viz.record import mission_events


def _frame(t, alt, thrust, cfg=0, q=0.0, mach=0.0, fairing=1.0, legs=0.0, vz=0.0, speed=0.0):
    return {"t": t, "alt": alt, "thrust": thrust, "cfg": cfg, "qdyn": q, "mach": mach, "fairing": fairing,
            "pay": [1.0], "legs": legs, "chute": 0.0, "speed": speed, "speed_rel": speed, "venu": [0, 0, vz]}


def test_launch_timeline():
    fr = [_frame(0, 0, 7e6), _frame(1, 1, 7e6, speed=5), _frame(50, 7e3, 7e6, q=29e3, mach=1.0, speed=330),
          _frame(60, 11e3, 7e6, q=25e3, mach=1.3, speed=420), _frame(140, 64e3, 7e6, q=400, mach=7, speed=2100),
          _frame(141, 65e3, 0.0, cfg=1, speed=2100), _frame(144, 67e3, 9e5, cfg=1, speed=2090),
          _frame(190, 110e3, 9e5, cfg=1, fairing=0.0, speed=2300), _frame(500, 200e3, 0.0, cfg=1, fairing=0.0, speed=7400)]
    ev = {e["label"]: e["t"] for e in mission_events(fr, "launch")}
    assert ev["LIFTOFF"] == 1 and ev["MAX-Q"] == 50 and ev["MACH 1"] == 50
    assert ev["MECO"] == 141 and ev["STAGE SEP"] == 141 and ev["SES-1"] == 144
    assert ev["FAIRING SEP"] == 190 and ev["SECO-1"] == 500


def test_return_burn_names():
    fr = [_frame(0, 70e3, 0.0, vz=300), _frame(10, 72e3, 2e6, vz=250), _frame(60, 90e3, 0.0, vz=50),
          _frame(150, 45e3, 2e6, vz=-1200), _frame(170, 35e3, 0.0, vz=-900), _frame(240, 3e3, 8e5, vz=-250),
          _frame(250, 800, 8e5, legs=0.5, vz=-90), _frame(275, 0.5, 0.0, legs=1.0, vz=0, speed=0.5)]
    labels = [e["label"] for e in mission_events(fr, "recovery")]
    assert labels[0] == "BOOSTBACK BURN"
    assert "ENTRY BURN" in labels and "LANDING BURN" in labels and "LEGS DEPLOY" in labels
    assert labels[-1] == "TOUCHDOWN"
