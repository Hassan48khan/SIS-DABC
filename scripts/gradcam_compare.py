"""Grad-CAM comparison of the CPS baseline and SIS + DABC.

For every test image of the notebook split it computes, for each model:
  * the prediction used in evaluation: mean of the two subnets' foreground probabilities > 0.5;
  * a segmentation Grad-CAM (Vinogradova et al., 2020): the target is the sum of the foreground-minus-background
    logit over the pixels of the reference lesion, so both models are explained for the same pixels; the
    gradients are taken at the output of decoder block d3 (64 x 64), CAM = ReLU(sum_k a_k A_k) with a_k the
    spatially averaged gradient; it is computed for each subnet, normalized to [0, 1], averaged over the two
    subnets and upsampled to 256 x 256;
  * the fraction of CAM mass inside the reference lesion and inside a 10-pixel band around its contour.
It writes per-image metrics (gradcam_per_image.csv) and the panels of the selected cases.
Usage: python gradcam_compare.py <run_dir> <out_dir> [device]
The model code is taken unchanged from sis_dabc_busi.ipynb (cells 0-3); it runs in fp32 here.
"""
import json, os, sys
import numpy as np

RUN_DIR, OUT = sys.argv[1], sys.argv[2]
DEVICE = sys.argv[3] if len(sys.argv) > 3 else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("BUSI_DIR", os.path.join(ROOT, "data", "BUSI"))
os.environ["OUT_DIR"] = os.path.join(OUT, "_nb")          # cell 0 writes config.json there, not into the run
nb = json.load(open(os.path.join(ROOT, "sis_dabc_busi.ipynb"), encoding="utf8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
g = {"__name__": "nb"}
for i in range(4):
    exec(compile(cells[i], f"<cell {i}>", "exec"), g)
torch, F, ndimage, pd = g["torch"], g["F"], g["ndimage"], g["pd"]
DualNet, test_data, test_items = g["DualNet"], g["test_data"], g["test_items"]

# the run's own split must be the one recomputed here
split = json.load(open(os.path.join(RUN_DIR, "split.json"), encoding="utf8"))
assert [t[0] for t in split["test"]] == [t[0] for t in test_items], "split differs from the run"

def load(method):
    ck = torch.load(os.path.join(RUN_DIR, "checkpoints", f"{method}_seed0_{g['ITERS']}it.pth"), map_location=DEVICE)
    net = DualNet(ours=(method == "ours")).to(DEVICE)
    net.load_state_dict(ck["model"]); net.eval()
    return net

def gradcam_subnet(unet, x, region):
    acts = {}
    def hook(_, __, out):
        out.retain_grad(); acts["a"] = out
    h = unet.d3.register_forward_hook(hook)
    logits, _, _ = unet(x)
    h.remove()
    score = ((logits[0, 1] - logits[0, 0]) * region).sum()
    unet.zero_grad(set_to_none=True)
    score.backward()
    A, G = acts["a"][0], acts["a"].grad[0]
    cam = torch.relu((G.mean((1, 2))[:, None, None] * A).sum(0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / (cam.max() + 1e-8)

def analyse(net, x_np, y_np):
    x = torch.from_numpy(x_np)[None, None].to(DEVICE)
    region = torch.from_numpy(y_np).to(DEVICE)
    cams = [gradcam_subnet(net.net1, x, region), gradcam_subnet(net.net2, x, region)]
    cam = (cams[0] + cams[1]) / 2
    with torch.no_grad():
        p1 = torch.softmax(net.net1(x)[0], 1)[0, 1]; p2 = torch.softmax(net.net2(x)[0], 1)[0, 1]
    prob = ((p1 + p2) / 2).cpu().numpy()
    return prob, cam

def band(y, w=10):
    yb = y.astype(bool)
    return ndimage.binary_dilation(yb, iterations=w) & ~ndimage.binary_erosion(yb, iterations=w)

nets = {m: load(m) for m in ("cps", "ours")}
rows, maps = [], {}
for k, ((x, y), (img_p, _)) in enumerate(zip(test_data, test_items)):
    gt = y.astype(bool)
    r = dict(idx=k, image=os.path.basename(img_p), cls=os.path.basename(os.path.dirname(img_p)), area=int(gt.sum()))
    for m, net in nets.items():
        prob, cam = analyse(net, x, y)
        pred = prob > 0.5
        r[f"dice_{m}"] = float(g["dice_np"](pred, gt))
        hd, asd = g["boundary_metrics"](pred, gt)
        r[f"hd95_{m}"], r[f"asd_{m}"] = float(hd), float(asd)
        r[f"cam_in_{m}"] = float(cam[gt].sum() / (cam.sum() + 1e-8))
        r[f"cam_band_{m}"] = float(cam[band(gt)].sum() / (cam.sum() + 1e-8))
        maps[(k, m)] = (prob, cam)
    rows.append(r)
df = pd.DataFrame(rows)
df["gain"] = df["dice_ours"] - df["dice_cps"]
df.to_csv(os.path.join(OUT, "gradcam_per_image.csv"), index=False)
print(df[["dice_cps", "dice_ours", "hd95_cps", "hd95_ours", "cam_in_cps", "cam_in_ours",
          "cam_band_cps", "cam_band_ours"]].mean().round(4).to_string())
print("images where ours > cps:", int((df.gain > 0).sum()), "of", len(df))
np.savez_compressed(os.path.join(OUT, "maps.npz"),
                    **{f"{m}_{k}_{t}": maps[(k, m)][j] for (k, m) in maps for j, t in enumerate(("prob", "cam"))},
                    **{f"x_{k}": test_data[k][0] for k in range(len(test_data))},
                    **{f"y_{k}": test_data[k][1] for k in range(len(test_data))})
print("saved", OUT)
