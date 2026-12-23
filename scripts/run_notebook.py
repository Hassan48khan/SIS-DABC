"""Runs sis_dabc_busi.ipynb as a script: trains the CPS baseline and then SIS + DABC, evaluates both on the
test split and writes the figures, exactly as the notebook does. Two small patches are applied to the code cells:
  1. the checkpoint also stores the final class prototypes (needed by scripts/explain_panels.py);
  2. the U-Net layers run in bf16 autocast on CUDA (fits an 8 GB GPU); outputs, losses, prototypes and the
     optimizer stay in fp32. Model, losses and hyperparameters are unchanged.
Usage (from the repository root):  python scripts/run_notebook.py
Environment variables (optional): BUSI_DIR, OUT_DIR, ITERS, EVAL_EVERY, SEEDS (e.g. "0,1,2"), BASE_CH.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("BUSI_DIR", os.path.join(ROOT, "data", "BUSI"))
os.environ.setdefault("OUT_DIR", os.path.join(ROOT, "outputs", "busi_run"))
os.environ.setdefault("ITERS", "6000")

nb = json.load(open(os.path.join(ROOT, "sis_dabc_busi.ipynb"), encoding="utf8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def patch(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)

cells[4] = patch(cells[4], 'torch.save({"model": net.state_dict(), "hist": hist, "config": CONFIG},',
                 'torch.save({"model": net.state_dict(), "hist": hist, "config": CONFIG, "proto": proto.cpu()},')
cells[2] = patch(cells[2], '''    def forward(self, x):
        e1 = self.e1(x)''', '''    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
            logits, sdm, f = self._forward(x)
        return logits.float(), (sdm.float() if sdm is not None else None), f.float()

    def _forward(self, x):
        e1 = self.e1(x)''')

if __name__ == "__main__":
    g = {"__name__": "__main__"}
    for i, src in enumerate(cells):
        print(f"\n===== cell {i} =====", flush=True)
        exec(compile(src, f"<cell {i}>", "exec"), g)
    print("DONE", flush=True)
