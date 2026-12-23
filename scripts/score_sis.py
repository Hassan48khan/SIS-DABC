"""Scores every validation image for how clearly it shows the three parts of SIS (trained SIS + DABC model):
   zero level set of the predicted SDM vs GT (Dice), clean vs speckled shape map (Dice of their interiors),
   soft mask T^-1(phi) vs p1 (Dice). Also lists the gain of SIS + DABC over CPS."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]
os.environ.setdefault("PAN_DIR", os.path.join(os.path.dirname(HERE), "outputs", "panels_score"))
sys.path.insert(0, HERE)
import explain_panels as E

rows = []
for k, (x, y) in enumerate(E.val_data):
    gt = y.astype(bool)
    p1, p2, s, _ = E.forward(E.ours, x)
    rng = np.random.default_rng(E.SEED)
    xs = E.speckle_np(x, rng)
    _, _, ss, _ = E.forward(E.ours, xs)
    q1, q2, _, _ = E.forward(E.cps, x)
    soft = 1 / (1 + np.exp(np.clip(E.K_SIG * s, -50, 50)))
    d_o = E.dice_np((p1 + p2) / 2 > 0.5, gt); d_c = E.dice_np((q1 + q2) / 2 > 0.5, gt)
    r = dict(k=k, img=os.path.basename(E.val_items[k][0]), d_ours=d_o, gain=d_o - d_c,
             sdm_gt=E.dice_np(s < 0, gt), spk=E.dice_np(s < 0, ss < 0), cpl=E.dice_np(soft > 0.5, p1 > 0.5))
    r["score"] = r["sdm_gt"] + r["spk"] + r["cpl"]
    rows.append({a: (round(float(b), 3) if not isinstance(b, str) else b) for a, b in r.items()})
rows.sort(key=lambda r: -r["score"])
json.dump(rows, open(os.path.join(os.path.dirname(HERE), "outputs", "sis_scores.json"), "w"), indent=1)
for r in rows[:12]:
    print(r)
