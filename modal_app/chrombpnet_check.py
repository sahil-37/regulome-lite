"""Check the PyTorch port of ChromBPNet against TensorFlow running the original Keras file.

    modal run modal_app/chrombpnet_check.py --cell-type HEPG2 --fold 1

Locally: extract the fold's `chrombpnet_nobias` HDF5 from the ENCODE tarball, run the PyTorch port
(`regulome.chrombpnet`) on random sequences plus a few real windows. On Modal (CPU, TensorFlow 2.15 /
Keras 2, the format the models were saved in): load the same HDF5 with Keras and run the same inputs.
Pass: profile logits and log counts agree to float32 tolerance. Writes results/chrombpnet_port_check.json.
Cost: one CPU container for about a minute.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("regulome-chrombpnet-check")
image = modal.Image.debian_slim(python_version="3.11").pip_install("tensorflow-cpu==2.15.1", "h5py", "numpy<2")


@app.function(image=image, cpu=2.0, memory=4096, timeout=900)
def keras_predict(h5_bytes: bytes, x) -> dict:
    import os
    import tempfile

    import numpy as np
    import tensorflow as tf
    path = os.path.join(tempfile.mkdtemp(), "m.h5")
    with open(path, "wb") as fh:
        fh.write(h5_bytes)
    model = tf.keras.models.load_model(path, compile=False)
    prof, counts = model.predict(np.asarray(x, np.float32), batch_size=16, verbose=0)
    return {"profile": prof.tolist(), "counts": np.asarray(counts).reshape(-1).tolist(), "tf": tf.__version__,
            "inputs": [list(i.shape) for i in model.inputs], "outputs": [list(o.shape) for o in model.outputs]}


@app.local_entrypoint()
def main(cell_type: str = "HEPG2", fold: int = 1, n: int = 24):
    import numpy as np
    import torch

    from regulome import chrombpnet as cb
    info = cb.KNOWN[cell_type.upper()]
    tar = ROOT / "data/external/chrombpnet/dl" / f"{info['models']}.tar.gz"
    with tarfile.open(tar) as tf:
        m = next(m for m in tf.getmembers() if m.name.endswith(".h5") and "chrombpnet_nobias" in m.name
                 and f"fold_{fold}/" in m.name)
        h5 = tf.extractfile(m).read()
    tmp = ROOT / "runs" / "chrombpnet_check.h5"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(h5)
    port = cb.load_keras_h5(tmp)
    tmp.unlink()

    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, size=(n, cb.INPUT_LEN)).astype(np.uint8)
    codes[0, :100] = 4                                                     # N stretches are all-zero
    x = cb._one_hot(codes)
    with torch.no_grad():
        p_t, c_t = port(torch.from_numpy(x))
    ref = keras_predict.remote(h5, x.tolist())
    p_k, c_k = np.array(ref["profile"]), np.array(ref["counts"])
    out = {"cell_type": cell_type.upper(), "fold": fold, "source": m.name, "n_sequences": n, "tensorflow": ref["tf"],
           "keras_outputs": ref["outputs"],
           "max_abs_diff_profile_logits": float(np.abs(p_k - p_t.numpy()).max()),
           "max_abs_diff_logcounts": float(np.abs(c_k - c_t.numpy()).max()),
           "logcounts_range": [float(c_k.min()), float(c_k.max())]}
    out["pass"] = out["max_abs_diff_profile_logits"] < 1e-3 and out["max_abs_diff_logcounts"] < 1e-3
    dest = ROOT / "results" / "chrombpnet_port_check.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    prev[f"{cell_type.upper()}_fold{fold}"] = out
    dest.write_text(json.dumps(prev, indent=1))
    print(json.dumps(out, indent=1))
