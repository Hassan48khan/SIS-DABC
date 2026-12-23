"""Explainability panels for the SIS and DABC diagrams.

Loads the SIS + DABC checkpoint written by scripts/run_notebook.py (the notebook's own model, losses and settings),
picks validation images, and writes one PNG per panel plus a JSON file with the numbers that the panels show.
Every map is computed exactly as in the training loop of the notebook (cell 4):
  SIS   phi_hat = tanh head of Net1; speckle x~ = clip(x * eta), eta ~ Gamma(L, L); band |phi_bar| < TAU;
        weighted squared difference (1 + BETA b)(phi_bar - phi_hat(x~))^2; T^-1(phi) = sigmoid(-K_SIG phi)
  DABC  delta = |p1 - p2|; omega = clip((DELTA_HI - delta) / (DELTA_HI - DELTA_LO), 0, 1); band from phi_bar;
        cosine similarity of Net1 decoder features with the final EMA prototypes; per-anchor loss
        -omega log softmax(<f, z>/KAPPA) on the band.
Usage:  python explain_panels.py [case_index_in_validation_split ...]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("BUSI_DIR", os.path.join(ROOT, "data", "BUSI"))
os.environ.setdefault("OUT_DIR", os.path.join(ROOT, "outputs", "busi_run"))
os.environ.setdefault("ITERS", "6000")

nb = json.load(open(os.path.join(ROOT, "sis_dabc_busi.ipynb"), encoding="utf8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
g = {"__name__": "explain"}
for i in (0, 1, 2, 3):                      # configuration, data, models, losses (no training)
    exec(compile(cells[i], f"<cell {i}>", "exec"), g)
globals().update({k: v for k, v in g.items() if not k.startswith("__")})

import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors
from PIL import Image

PAN = os.environ.get("PAN_DIR", os.path.join(ROOT, "outputs", "panels"))
os.makedirs(PAN, exist_ok=True)

def load(method):
    ck = torch.load(os.path.join(CKPT_DIR, f"{method}_seed0_{ITERS}it.pth"), map_location=DEV)
    net = DualNet(ours=(method == "ours")).to(DEV)
    net.load_state_dict(ck["model"]); net.eval()
    return net, ck.get("proto")

ours, proto = load("ours")
cps, _ = load("cps") if os.path.exists(os.path.join(CKPT_DIR, f"cps_seed0_{ITERS}it.pth")) else (None, None)

@torch.no_grad()
def forward(net, x):
    t = torch.from_numpy(x)[None, None].to(DEV)
    l1, s1, f1 = net.net1(t)
    l2, _, _ = net.net2(t)
    p1 = torch.softmax(l1, 1)[0, 1].cpu().numpy()
    p2 = torch.softmax(l2, 1)[0, 1].cpu().numpy()
    s = s1[0, 0].cpu().numpy() if s1 is not None else None
    return p1, p2, s, f1[0]

# ---------------------------------------------------------------- image writers
UP = 2  # 256 -> 512 px

def rgb_of(a, cmap, vmin, vmax):
    n = mcolors.Normalize(vmin, vmax)
    return (plt.get_cmap(cmap)(n(np.clip(a, vmin, vmax)))[..., :3] * 255).astype(np.uint8)

def gray(a):
    return np.repeat((np.clip(a, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)

def edge(mask):
    m = mask.astype(bool)
    return m ^ ndimage.binary_erosion(m, iterations=1)

def save(name, rgb, contours=()):
    """contours: list of (mask, (r,g,b)) drawn as 1-px (at 256) lines, thickened after upsampling."""
    im = np.kron(rgb, np.ones((UP, UP, 1), np.uint8))
    for m, col in contours:
        e = edge(m)
        e = np.kron(e, np.ones((UP, UP), bool))
        e = ndimage.binary_dilation(e, iterations=1)
        im[e] = col
    Image.fromarray(im).save(os.path.join(PAN, name + ".png"))

def colorbar(name, cmap, vmin, vmax, ticks, label=None):
    fig = plt.figure(figsize=(0.32, 1.6), dpi=300)
    ax = fig.add_axes([0.05, 0.04, 0.32, 0.92])
    cb = matplotlib.colorbar.ColorbarBase(ax, cmap=plt.get_cmap(cmap), norm=mcolors.Normalize(vmin, vmax), ticks=ticks)
    cb.ax.tick_params(labelsize=6, length=2, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.savefig(os.path.join(PAN, name + ".pdf"), transparent=True)
    plt.close(fig)

RED, LIME, YEL, CYAN, WHITE, BLACK = (230, 30, 30), (60, 220, 60), (255, 220, 0), (0, 230, 255), (255, 255, 255), (0, 0, 0)

# ---------------------------------------------------------------- case selection
def score_cases():
    rows = []
    for k, (x, y) in enumerate(val_data):
        p1, p2, s, _ = forward(ours, x)
        gt = y.astype(bool)
        d_o = dice_np((p1 + p2) / 2 > 0.5, gt)
        d_c = np.nan
        if cps is not None:
            q1, q2, _, _ = forward(cps, x)
            d_c = dice_np((q1 + q2) / 2 > 0.5, gt)
        band = np.abs(s) < TAU
        delta = np.abs(p1 - p2)
        rows.append(dict(k=k, img=os.path.basename(val_items[k][0]), d_ours=float(d_o), d_cps=float(d_c),
                         gain=float(d_o - d_c), fg=float(gt.mean()),
                         band_delta=float(delta[band].mean()) if band.any() else 0.0,
                         band_omit=float((delta[band] >= DELTA_HI).mean()) if band.any() else 0.0))
    return rows

def make_case(k, tag):
    x, y = val_data[k]
    gt = y.astype(bool)
    p1, p2, s_clean, f1 = forward(ours, x)
    rng = np.random.default_rng(SEED)
    xs = speckle_np(x, rng)
    _, _, s_spk, _ = forward(ours, xs)
    s_gt = sdm_gt_batch(y[None])[0]
    info = dict(k=k, image=os.path.basename(val_items[k][0]))

    # ---------------- SIS (a) signed distance representation
    save(f"{tag}_img", gray(x))
    save(f"{tag}_img_gt", gray(x), [(gt, LIME)])
    save(f"{tag}_gtmask", gray(gt.astype(float)))
    save(f"{tag}_sdm_gt", rgb_of(s_gt, "RdBu_r", -1, 1), [(s_gt < 0, BLACK)])
    save(f"{tag}_sdm_pred", rgb_of(s_clean, "RdBu_r", -1, 1), [(s_clean < 0, BLACK)])
    err_a = (s_clean - s_gt) ** 2
    save(f"{tag}_sdm_err", rgb_of(err_a, "magma", 0, 0.05), [(gt, CYAN)])
    info["sis_a_mse"] = float(err_a.mean())
    bgt = np.abs(s_gt) < TAU
    info.update(sis_a_err_gtband=float(err_a[bgt].mean()), sis_a_err_out=float(err_a[~bgt].mean()),
                dice_sdm_zero_vs_gt=float(dice_np(s_clean < 0, gt)))
    # ---------------- SIS (b) speckle-invariant consistency
    save(f"{tag}_img_spk", gray(xs))
    save(f"{tag}_sdm_spk", rgb_of(s_spk, "RdBu_r", -1, 1), [(s_spk < 0, BLACK)])
    band = np.abs(s_clean) < TAU
    save(f"{tag}_band", gray(x * 0.55), [])
    bimg = gray(x * 0.55); bimg[band] = (0.45 * bimg[band] + 0.55 * np.array(YEL)).astype(np.uint8)
    save(f"{tag}_band", bimg)
    wdiff = (1 + BETA * band) * (s_clean - s_spk) ** 2
    vmax_b = float(np.percentile(wdiff, 99.5)) or 1e-3
    save(f"{tag}_sic_map", rgb_of(wdiff, "magma", 0, vmax_b), [(s_clean < 0, CYAN)])
    info.update(sis_b_vmax=vmax_b, sis_b_loss=float(wdiff.sum() / (1 + BETA * band).sum()),
                sis_b_absdiff_band=float(np.abs(s_clean - s_spk)[band].mean()),
                sis_b_absdiff_all=float(np.abs(s_clean - s_spk).mean()),
                dice_clean_vs_speckled=float(dice_np(s_clean < 0, s_spk < 0)))
    # ---------------- SIS (c) shape-to-segmentation coupling
    soft = 1 / (1 + np.exp(np.clip(K_SIG * s_clean, -50, 50)))
    save(f"{tag}_tinv", rgb_of(soft, "viridis", 0, 1))
    save(f"{tag}_p1", rgb_of(p1, "viridis", 0, 1))
    cmap_c = (p1 - soft) ** 2
    save(f"{tag}_s2s_map", rgb_of(cmap_c, "magma", 0, 1), [(gt, CYAN)])
    info.update(sis_c_loss=float(cmap_c.mean()), dice_tinv_vs_p1=float(dice_np(soft > 0.5, p1 > 0.5)))

    # ---------------- DABC
    save(f"{tag}_p2", rgb_of(p2, "viridis", 0, 1))
    delta = np.abs(p1 - p2)
    save(f"{tag}_delta", rgb_of(delta, "inferno", 0, 1), [(gt, CYAN)])
    omega = np.clip((DELTA_HI - delta) / (DELTA_HI - DELTA_LO), 0, 1)
    save(f"{tag}_omega", rgb_of(omega, "RdYlGn", 0, 1))
    # routing on the band: green embrace, yellow transition, red omit (outside band: dimmed image)
    rimg = gray(x * 0.5)
    emb, omi = band & (delta <= DELTA_LO), band & (delta >= DELTA_HI)
    tra = band & ~emb & ~omi
    rimg[emb] = (40, 190, 60); rimg[tra] = (255, 200, 0); rimg[omi] = (230, 30, 30)
    save(f"{tag}_route", rimg)
    pred = (p1 + p2) / 2 > 0.5
    err = pred != gt
    eimg = gray(x * 0.5); eimg[err] = (255, 60, 200)
    save(f"{tag}_err", eimg, [(gt, LIME)])
    # prototypes: cosine similarity of Net1 features with z^1 and z^0, contrastive foreground posterior
    f = F.normalize(f1.permute(1, 2, 0).reshape(-1, f1.shape[0]), dim=1)
    P = F.normalize(proto.to(f.device), dim=1)
    sim = (f @ P.t()).reshape(IMG, IMG, 2).cpu().numpy()
    post = torch.softmax(torch.from_numpy(sim) / KAPPA, -1)[..., 1].numpy()
    save(f"{tag}_sim_fg", rgb_of(sim[..., 1], "coolwarm", -1, 1), [(gt, BLACK)])
    save(f"{tag}_sim_bg", rgb_of(sim[..., 0], "coolwarm", -1, 1), [(gt, BLACK)])
    save(f"{tag}_proto_post", rgb_of(post, "viridis", 0, 1), [(gt, WHITE)])
    yhat = (p1 > 0.5).astype(int)
    lcon = -np.log(np.take_along_axis(np.stack([1 - post, post], -1), yhat[..., None], -1)[..., 0] + 1e-8)
    lmap = np.where(band, omega * lcon, np.nan)
    vmax_l = float(np.nanpercentile(lmap, 99)) if band.any() else 1.0
    limg = gray(x * 0.4)
    lm = rgb_of(np.nan_to_num(lmap), "magma", 0, vmax_l or 1.0)
    limg[band] = lm[band]
    save(f"{tag}_lcon", limg)
    # anchors sampled from the band with probability proportional to omega (as in Alg. 4.2), for display
    ij = np.argwhere(band)
    w = omega[band]
    rs = np.random.default_rng(0)
    n_a = min(45, int((w > 0).sum()))
    sel = rs.choice(len(ij), size=n_a, replace=False, p=w / w.sum()) if n_a > 0 else []
    anchors = ij[sel] if n_a > 0 else np.zeros((0, 2), int)
    np.save(os.path.join(PAN, f"{tag}_anchors.npy"), anchors)
    aimg = np.kron(gray(x * 0.6), np.ones((UP, UP, 1), np.uint8))
    bm = np.kron(band, np.ones((UP, UP), bool))
    aimg[bm] = (0.7 * aimg[bm] + 0.3 * np.array(YEL)).astype(np.uint8)
    yy, xx = np.mgrid[:IMG * UP, :IMG * UP]
    for (i, j) in anchors:
        col = (255, 140, 40) if yhat[i, j] == 1 else (80, 160, 255)
        r = 6 + 5 * omega[i, j]
        d = (yy - i * UP) ** 2 + (xx - j * UP) ** 2
        aimg[d <= (r + 1.2) ** 2] = (0, 0, 0)
        aimg[d <= r ** 2] = col
    Image.fromarray(aimg).save(os.path.join(PAN, f"{tag}_anchors.png"))
    # 2-D view of band features: PCA of normalized Net1 features of band pixels, with prototypes
    fb = f.reshape(IMG, IMG, -1)[torch.from_numpy(band).to(f.device)].cpu().numpy()
    if len(fb) > 3:
        mu = fb.mean(0); U, S, Vt = np.linalg.svd(fb - mu, full_matrices=False)
        proj = (fb - mu) @ Vt[:2].T
        pz = (P.cpu().numpy() - mu) @ Vt[:2].T
        cls = yhat[band]; om = omega[band]
        fig = plt.figure(figsize=(1.7, 1.7), dpi=300)
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
        sub = rs.choice(len(proj), size=min(1500, len(proj)), replace=False)
        cols = np.where(cls[sub] == 1, "#C55A11", "#2F5597")
        ax.scatter(proj[sub, 0], proj[sub, 1], s=1.2, c=cols, alpha=np.clip(0.15 + 0.85 * om[sub], 0, 1), linewidths=0)
        ax.scatter(pz[:, 0], pz[:, 1], marker="*", s=70, c=["#2F5597", "#C55A11"], edgecolors="k", linewidths=0.5, zorder=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_linewidth(0.4)
        fig.savefig(os.path.join(PAN, f"{tag}_pca.png"))
        plt.close(fig)
        info["pca_var"] = [float(v) for v in (S[:2] ** 2 / (S ** 2).sum())]
    info.update(
        dice_ours=float(dice_np(pred, gt)), dice_net1=float(dice_np(p1 > 0.5, gt)), dice_net2=float(dice_np(p2 > 0.5, gt)),
        band_px=int(band.sum()), band_embrace=float(emb.sum() / max(band.sum(), 1)),
        band_transition=float(tra.sum() / max(band.sum(), 1)), band_omit=float(omi.sum() / max(band.sum(), 1)),
        delta_band_err=float(delta[band & err].mean()) if (band & err).any() else None,
        delta_band_correct=float(delta[band & ~err].mean()) if (band & ~err).any() else None,
        err_in_omit=float(err[omi].mean()) if omi.any() else None,
        err_in_embrace=float(err[emb].mean()) if emb.any() else None,
        lcon_vmax=vmax_l, n_anchors=int(n_a))
    if cps is not None:
        q1, q2, _, _ = forward(cps, x)
        qp = (q1 + q2) / 2 > 0.5
        info["dice_cps"] = float(dice_np(qp, gt))
        save(f"{tag}_cmp", gray(x), [(gt, LIME), (qp, RED), (pred, YEL)])
    return info

if __name__ == "__main__":
    rows = score_cases()
    json.dump(rows, open(os.path.join(PAN, "val_scores.json"), "w"), indent=1)
    ks = [int(a) for a in sys.argv[1:]]
    if not ks:
        good = sorted(rows, key=lambda r: (-r["gain"] if not np.isnan(r["gain"]) else 0, -r["d_ours"]))
        ks = [r["k"] for r in good[:6]]
    out = {}
    for n, k in enumerate(ks):
        out[f"case{n}"] = make_case(k, f"case{n}")
        print(json.dumps(out[f"case{n}"]))
    for nm, cmap in [("sdm", "RdBu_r"), ("prob", "viridis"), ("delta", "inferno"), ("omega", "RdYlGn"),
                     ("sim", "coolwarm"), ("err", "magma")]:
        strip = (plt.get_cmap(cmap)(np.linspace(0, 1, 256))[None, :, :3].repeat(16, 0) * 255).astype(np.uint8)
        Image.fromarray(strip).save(os.path.join(PAN, f"strip_{nm}.png"))
    colorbar("cb_sdm", "RdBu_r", -1, 1, [-1, 0, 1])
    colorbar("cb_prob", "viridis", 0, 1, [0, 0.5, 1])
    colorbar("cb_delta", "inferno", 0, 1, [0, 0.3, 0.6, 1])
    colorbar("cb_omega", "RdYlGn", 0, 1, [0, 0.5, 1])
    colorbar("cb_sim", "coolwarm", -1, 1, [-1, 0, 1])
    json.dump(out, open(os.path.join(PAN, "cases.json"), "w"), indent=1)
