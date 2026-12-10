"""The workbench API (regulome.web.server) on the synthetic genome: no network, no Modal."""
import io
import json
import shutil
import stat
import zipfile

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from test_bundle import (  # noqa: E402
    CROP,
    SEQ_LEN,
    _train,
    ds_root,  # noqa: E402,F401  (fixture)
)

from regulome.bundle import write_bundle  # noqa: E402
from regulome.web import server  # noqa: E402

N_OUT = SEQ_LEN // 32 - 2 * CROP


@pytest.fixture
def app_dirs(ds_root, tmp_path):  # noqa: F811
    bundles = tmp_path / "bundles"
    seq = bundles / "seq"
    seq.mkdir(parents=True)
    for s in (0, 1):
        shutil.copy(_train(ds_root, tmp_path / f"r{s}", s), seq / f"seed{s}.pt")
    write_bundle(seq, "test-seq", ["seed0.pt", "seed1.pt"], "sequence", "two tiny seeds",
                 tiers={"track": "t1", "high": 1e9, "review": 0.0})
    aux = bundles / "aux"
    aux.mkdir()
    shutil.copy(_train(ds_root, tmp_path / "ra", 0, tracks=["t2"], aux=["t1"]), aux / "seed0.pt")
    write_bundle(aux, "test-aux", ["seed0.pt"], "dna+atac", "aux model")
    return bundles


@pytest.fixture
def client(app_dirs, world, ds_root, tmp_path):  # noqa: F811
    app = server.create_app(bundles_dir=app_dirs, genome=[world["fasta"]], measured=ds_root, device="cpu",
                            repo=tmp_path / "no-repo")
    return TestClient(app)


def _chrA(world):
    from pyfaidx import Fasta
    return str(Fasta(str(world["fasta"]))["chrA"][:]).upper()


def test_config_and_page(client):
    c = client.get("/api/config").json()
    assert {b["dir"] for b in c["bundles"]} == {"seq", "aux"}
    assert c["genome"] == {"chrA": 3217, "chrB": 1600} and c["measured_chroms"] == ["chrA", "chrB"]
    assert c["examples"] == [] and c["allow_spend"] is False
    assert "regulome workbench" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_predict_locus_with_measured_and_split(client):
    r = client.post("/api/predict/locus", json={"bundle": "seq", "chrom": "chrA", "center": 600})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["mean"]) == len(d["std"]) == 2 and len(d["mean"][0]) == N_OUT
    assert d["start"] % 32 == 0 and d["end"] - d["start"] == N_OUT * 32
    assert d["split"] == "train" and "fit, not generalization" in d["split_note"]
    m = np.array(d["measured"]["t2"], dtype=float)
    peak = slice(320 // 32 - d["start"] // 32, 640 // 32 - d["start"] // 32)             # the fixture's peak
    assert len(m) == N_OUT and np.allclose(m[peak], 50.0) and np.allclose(np.delete(m, np.r_[peak]), 5.0)
    bad = client.post("/api/predict/locus", json={"bundle": "seq", "chrom": "chr99", "center": 1})
    assert bad.status_code == 400 and "not in the loaded genome" in bad.json()["detail"]
    assert client.post("/api/predict/locus", json={"bundle": "../x", "chrom": "chrA", "center": 1}).status_code == 404


def test_sequence_input_matches_genome_input(client, world):
    d = client.post("/api/predict/locus", json={"bundle": "seq", "chrom": "chrA", "center": 1600}).json()
    start = d["start"] - CROP * 32
    seq = _chrA(world)[start:start + SEQ_LEN]
    s = client.post("/api/predict/locus", json={"bundle": "seq", "sequence": ">x\n" + seq}).json()
    assert np.allclose(s["mean"], d["mean"], atol=1e-3) and s["measured"] is None
    short = client.post("/api/predict/locus", json={"bundle": "seq", "sequence": seq[:-5]})
    assert short.status_code == 400 and "must be" in short.json()["detail"]


def test_dna_atac_bundle(client, ds_root):  # noqa: F811
    no = client.post("/api/predict/locus", json={"bundle": "aux", "chrom": "chrA", "center": 1600})
    assert no.status_code == 400 and "ATAC" in no.json()["detail"]
    preset = client.get("/api/config").json()["atac_presets"][0]
    d = client.post("/api/predict/locus", json={"bundle": "aux", "chrom": "chrA", "center": 1600,
                                                "atac": preset}).json()
    assert d["tracks"] == ["t2"] and d["std"] is None
    refused = client.post("/api/predict/variants", data={"bundle": "aux", "text": "chrA:1500 A>G"})
    assert refused.status_code == 400 and "sequence-only" in refused.json()["detail"]


def test_export_bigwig_zip_and_npz(client):
    req = {"bundle": "seq", "chrom": "chrA", "center": 1600}
    z = zipfile.ZipFile(io.BytesIO(client.post("/api/predict/locus/export", json=req | {"format": "bigwig"}).content))
    names = z.namelist()
    assert sorted(n.split(".", 1)[1] for n in names if n.endswith(".bw")) == [
        "t1.bw", "t1.std.bw", "t2.bw", "t2.std.bw"]
    assert "README.txt" in names and all(n.startswith("test-seq_chrA_") for n in names if n.endswith(".bw"))
    npz = np.load(io.BytesIO(client.post("/api/predict/locus/export", json=req | {"format": "npz"}).content))
    assert npz["mean"].shape == (N_OUT, 2) and list(npz["tracks"]) == ["t1", "t2"]


def test_score_variants_text_and_vcf(client, world):
    s = _chrA(world)
    alt = lambda b: "ACGT"[("ACGT".index(b) + 1) % 4]  # noqa: E731
    text = f"chrA:1,500 {s[1499]}>{alt(s[1499])}\nnot a variant\n"
    vcf = (f"##fileformat=VCFv4.2\nchrA\t2000\trsX\t{s[1999]}\t{alt(s[1999])}\n"
           f"chrA\t2100\t.\t{s[2099]}T\t{s[2099]}\n"                         # an indel: skipped
           "chr99\t10\t.\tA\tG\n")
    r = client.post("/api/predict/variants", data={"bundle": "seq", "text": text, "radius": "64"},
                    files={"file": ("x.vcf", vcf, "text/plain")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["n"] == 3 and d["skipped"] == 2 and d["rank_by"] == "mu_t1" and d["bundle_dir"] == "seq"
    by = {row["id"]: row for row in d["rows"]}
    assert by["rsX"]["tier"] == "review" and by["rsX"]["split"] == "train" and by["rsX"]["sd_t1"] is not None
    assert by["chr99:10A>G"]["tier"] == "chromosome not loaded" and by["chr99:10A>G"]["mu_t1"] is None
    assert d["rows"][-1]["id"] == "chr99:10A>G"                                 # unscored rows rank last
    assert client.post("/api/predict/variants", data={"bundle": "seq", "text": "nothing"}).status_code == 400
    assert client.post("/api/predict/variants", data={"bundle": "seq", "text": text, "radius": "7"}).status_code == 400


def test_variant_overlay(client, world):
    s = _chrA(world)
    ref, alt = s[1499], "ACGT"[("ACGT".index(s[1499]) + 2) % 4]
    d = client.post("/api/predict/variant-overlay", json={"bundle": "seq", "chrom": "chrA", "pos": 1500,
                                                          "ref": ref, "alt": alt, "flank_bins": 4}).json()
    n = len(d["ref_mean"][0])
    assert len(d["ref_mean"]) == 2 and n == 9 and d["variant_bin"] == 4
    assert d["start"] <= 1499 < d["start"] + n * 32 and (1499 - d["start"]) // 32 == d["variant_bin"]
    assert not np.allclose(d["ref_mean"], d["alt_mean"])
    wrong = "ACGT"[("ACGT".index(ref) + 1) % 4]
    bad = client.post("/api/predict/variant-overlay", json={"bundle": "seq", "chrom": "chrA", "pos": 1500,
                                                            "ref": wrong, "alt": ref})
    assert bad.status_code == 400 and "does not match" in bad.json()["detail"]


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "modal_app").mkdir(parents=True)
    (repo / "modal_app" / "train.py").write_text("")
    (repo / "configs" / "train").mkdir(parents=True)
    (repo / "configs" / "train" / "mini.yaml").write_text("{}")
    (repo / "manifests").mkdir()
    (repo / "manifests" / "k562.tsv").write_text("track\n")
    (repo / "results").mkdir()
    modal = tmp_path / "modal"
    modal.write_text("#!/bin/sh\necho \"args: $*\"\necho '  [ok  ] data identity          signal files match'\n"
                     "echo '  [warn] replicate ceiling      none for dnase'\n"
                     "echo 'estimate: 3 x 5,000 steps ~ $0.20 of training (from ...)'\necho 'dry run: add --go to train'\n")
    modal.chmod(modal.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(server, "_modal_binary", lambda: str(modal))
    return repo


def _events(text):
    return [json.loads(x[6:]) for x in text.split("\n\n") if x.startswith("data: ")]


def test_retrain_dry_run_streams_checks(app_dirs, world, fake_repo):
    c = TestClient(server.create_app(bundles_dir=app_dirs, genome=[world["fasta"]], device="cpu", repo=fake_repo))
    with c.stream("POST", "/api/retrain", json={"tag": "t1"}) as r:
        assert r.status_code == 200
        ev = _events(r.read().decode())
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds[-1] == "done" and ev[-1]["code"] == 0
    checks = [e for e in ev if e["type"] == "check"]
    assert [(e["status"], e["check"]) for e in checks] == [("ok", "data identity"), ("warn", "replicate ceiling")]
    assert next(e for e in ev if e["type"] == "estimate")["usd"] == pytest.approx(0.20)
    assert "--go" not in ev[1]["line"] and "--tag t1" in ev[1]["line"]
    assert c.get("/api/retrain/job").json()["job"]["done"] is True
    assert list((fake_repo / "runs" / "ui").glob("t1-*.log"))                      # the log is kept on disk
    again = _events(c.get("/api/retrain/stream").text)                             # re-attach replays it
    assert [e["type"] for e in again] == kinds


def test_retrain_guards(app_dirs, world, fake_repo):
    c = TestClient(server.create_app(bundles_dir=app_dirs, genome=[world["fasta"]], device="cpu", repo=fake_repo))
    assert c.post("/api/retrain", json={"go": True, "confirm": "retrain"}).status_code == 403     # spend is off
    assert c.post("/api/retrain", json={"config": "nope"}).status_code == 400
    assert c.post("/api/retrain", json={"init_from": "../../etc"}).status_code == 400
    assert c.post("/api/retrain", json={"freeze_steps": 6000, "steps": 5000}).status_code == 400
    assert c.post("/api/retrain", json={"tag": "a b"}).status_code == 422
    paid = TestClient(server.create_app(bundles_dir=app_dirs, genome=[world["fasta"]], device="cpu", repo=fake_repo,
                                        allow_spend=True))
    r = paid.post("/api/retrain", json={"go": True, "tag": "ft", "confirm": "wrong"})
    assert r.status_code == 400 and "confirm" in r.json()["detail"]


@pytest.fixture
def research(app_dirs, tmp_path):
    """A platform-v1 combiner over the test bundle, one tiny ChromBPNet 'cell type' and annotation tables."""
    torch = pytest.importorskip("torch")
    import gzip

    from regulome import chrombpnet as cb
    from regulome import prioritize as pz
    torch.manual_seed(0)
    cells = tmp_path / "cbp"
    (cells / "TESTCELL").mkdir(parents=True)
    cb.save_pt(cb.build_bpnet(filters=4, n_dil_layers=1), cells / "TESTCELL" / "fold_0.pt", {})
    (cells / "TESTCELL" / "models.json").write_text(json.dumps({"cell_type": "TESTCELL", "biosample": "test cell",
        "folds": {"0": {"file": "fold_0.pt", "split": {"test": ["chrA", "chrB"], "valid": [], "train": []}}}}))
    feats = pz.OURS + pz.CBP + pz.ANNOT
    comb = pz.Combiner(feats, mu=[0.0] * len(feats), sd=[1.0] * len(feats), w=[-1.0] + [0.5] * len(feats),
                       meta={"sequence_bundle": "test-seq", "validated_cell_types": ["K562"], "spec": "combined"})
    (app_dirs / "platform-v1").mkdir()
    (app_dirs / "platform-v1" / "prioritizer.json").write_text(json.dumps(comb.to_json()))
    ann = tmp_path / "ann"
    ann.mkdir()
    with gzip.open(ann / "ncbiRefSeqCurated.txt.gz", "wt") as fh:
        fh.write("0\tNM_1\tchrA\t+\t1000\t2000\n")
    with gzip.open(ann / "genomicSuperDups.txt.gz", "wt") as fh:
        fh.write("0\tchrA\t1990\t2010\tx\t0\t+\tchrB\n")
    return {"chrombpnet_dir": cells, "annotations": ann}


def test_research_mode(app_dirs, world, ds_root, research):  # noqa: F811
    c = TestClient(server.create_app(bundles_dir=app_dirs, genome=[world["fasta"]], device="cpu", umap="none",
                                     **research))
    cfg = c.get("/api/config").json()
    assert cfg["research_mode"]["cell_types"] == [{"key": "TESTCELL", "name": "test cell", "validated": False}]
    assert cfg["research_mode"]["recalibration"] is None                 # the fixture bundle has none
    assert "platform-v1" not in {b["dir"] for b in cfg["bundles"]}
    s = _chrA(world)
    alt = lambda b: "ACGT"[("ACGT".index(b) + 1) % 4]  # noqa: E731
    text = "\n".join(f"chrA:{p} {s[p - 1]}>{alt(s[p - 1])}" for p in (1500, 2000, 2400)) + "\nchr99:5 A>G"
    r = c.post("/api/predict/variants", data={"bundle": "seq", "text": text, "cell_type": "testcell", "budget": "2"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["rank_by"] == "p_effect" and d["radius"] == 128 and d["research"]["budget"]["n"] == 2
    ps = [row["p_effect"] for row in d["rows"]]
    assert ps[:3] == sorted(ps[:3], reverse=True) and ps[3] is None                  # unscored last
    by = {row["pos"]: row for row in d["rows"]}
    assert by[2000]["segdup"] and "segmental duplication" in by[2000]["trust_reasons"]
    assert {by[p]["trust"] for p in (1500, 2000, 2400)} == {"plausible"}             # not an MPRA-validated cell
    assert "mappability unknown" in by[1500]["trust_reasons"]
    assert sum(row["in_budget"] for row in d["rows"]) == 2
    lo, hi = d["research"]["budget"]["interval"]
    assert lo <= d["research"]["budget"]["expected"] <= hi
    bad = c.post("/api/predict/variants", data={"bundle": "seq", "text": text, "cell_type": "LIVER"})
    assert bad.status_code == 400 and "chrombpnet fetch" in bad.json()["detail"]
    wrong = c.post("/api/predict/variants", data={"bundle": "aux", "text": text, "cell_type": "TESTCELL"})
    assert wrong.status_code == 400
