"""Model bundles: loading, locus prediction and export, VCF parsing and variant scoring (no network)."""
import shutil

import numpy as np
import pyBigWig
import pytest
import torch

from regulome.bundle import Bundle, parse_variant, read_vcf, write_bundle
from regulome.dataset import build
from regulome.train import train

SEQ_LEN, CROP = 1024, 4


@pytest.fixture
def ds_root(world):
    out = world["tmp"] / "ds"
    build(world["manifest"], world["fasta"], ["chrA", "chrB"], out, 32, {}, raw_dir=world["raw"],
          workers=1, log=lambda *_: None)
    return out


def _train(ds_root, out, seed, **data):
    cfg = {"wandb": None, "out": str(out),
           "data": {"root": str(ds_root), "train": ["chrA"], "valid": ["chrA"], "seq_len": SEQ_LEN,
                    "crop_bins": CROP, **data},
           "model": {"channels": [8, 8, 8, 8, 8], "n_layers": 1, "n_heads": 2, "dropout": 0.0},
           "train": {"batch_size": 4, "lr": 3e-3, "steps": 2, "eval_every": 2, "log_every": 2, "workers": 0,
                     "device": "cpu", "seed": seed}}
    train(cfg, log=lambda *_: None)
    return out / "best.pt"


@pytest.fixture
def bundles(ds_root, tmp_path):
    seq = tmp_path / "b_seq"
    seq.mkdir()
    for s in (0, 1):
        shutil.copy(_train(ds_root, tmp_path / f"r{s}", s), seq / f"seed{s}.pt")
    write_bundle(seq, "test-seq", ["seed0.pt", "seed1.pt"], "sequence", "two tiny seeds",
                 tiers={"track": "t1", "high": 1e9, "review": 0.0})
    aux = tmp_path / "b_aux"
    aux.mkdir()
    shutil.copy(_train(ds_root, tmp_path / "ra", 0, tracks=["t2"], aux=["t1"]), aux / "seed0.pt")
    write_bundle(aux, "test-aux", ["seed0.pt"], "dna+atac", "aux model")
    return Bundle.load(seq, "cpu"), Bundle.load(aux, "cpu")


def test_predict_locus_units_spread_and_sequence_input(bundles, world):
    b, _ = bundles
    res = b.predict_locus(genome=world["fasta"], chrom="chrA", start=1000)
    assert res["mean"].shape == res["std"].shape == (SEQ_LEN // 32 - 2 * CROP, 2)
    assert res["start"] == 1000 + CROP * 32 and res["end"] - res["start"] == res["mean"].shape[0] * 32
    assert (res["std"] > 0).any() and res["seeds"] == 2
    ck = torch.load(b.root / "seed0.pt", weights_only=False)
    raw = b.models[0](torch.from_numpy(b.window(world["fasta"], "chrA", 1000)[None]))[0].detach().numpy()
    one = b.predict_codes(b.window(world["fasta"], "chrA", 1000))[0]
    assert np.allclose(one.mean(0) / raw.mean(0), np.asarray(ck["scale"])[:2], rtol=0.2)  # scale applied
    from pyfaidx import Fasta
    s = str(Fasta(str(world["fasta"]))["chrA"][1000:1000 + SEQ_LEN])
    again = b.predict_locus(sequence=s)
    assert np.allclose(again["mean"], res["mean"], atol=1e-5)
    with pytest.raises(ValueError):
        b.predict_locus(sequence=s[:-1])


def test_export_bigwig_round_trip(bundles, world, tmp_path):
    b, _ = bundles
    res = b.predict_locus(genome=world["fasta"], chrom="chrA", start=0)
    paths = b.export(res, tmp_path / "out.bw")
    assert [p.name for p in paths] == ["out.t1.bw", "out.t2.bw"]
    bw = pyBigWig.open(str(paths[1]))
    got = np.array(bw.values("chrA", res["start"], res["end"]))[::32]
    bw.close()
    assert np.allclose(got, res["mean"][:, 1], rtol=1e-5)
    assert b.export(res, tmp_path / "out.npy")[0].exists()


def test_dna_atac_bundle_needs_atac_and_refuses_variants(bundles, world, ds_root):
    _, a = bundles
    with pytest.raises(ValueError):
        a.predict_locus(genome=world["fasta"], chrom="chrA", start=0)
    res = a.predict_locus(genome=world["fasta"], chrom="chrA", start=0, atac=ds_root)
    assert res["mean"].shape == (SEQ_LEN // 32 - 2 * CROP, 1) and "std" not in res
    x = a.aux_input(ds_root, "chrA", 0)
    assert x.shape == (32, 1) and x[10:20].mean() > 2 * x[25:].mean()        # the fixture's peak, bins 10..19
    with pytest.raises(ValueError, match="sequence-only"):
        a.score_variants(read_vcf("chrA\t1500\t.\tA\tG"), world["fasta"])


def test_read_vcf_and_parse_variant():
    text = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n8\t100\trs1\tG\tA,T\nchr8\t200\t.\tAT\tA\nchr8\t300\t.\tc\tg\n"
    v = read_vcf(text)
    assert list(v.chrom) == ["chr8"] * 3 and list(v.alt) == ["A", "T", "G"] and v.id.iloc[2] == "chr8:300C>G"
    assert parse_variant("chr8:127,736,200 G>A") == {"chrom": "chr8", "pos": 127736200, "id": "chr8:127736200G>A",
                                                     "ref": "G", "alt": "A"}


def test_score_variants(bundles, world):
    b, _ = bundles
    from pyfaidx import Fasta
    chrA = str(Fasta(str(world["fasta"]))["chrA"][:]).upper()
    pos = [1500, 2000]
    rows = [f"chrA\t{p}\t.\t{chrA[p - 1]}\t{'ACGT'[('ACGT'.index(chrA[p - 1]) + 1) % 4]}" for p in pos]
    wrong = "ACGT"[("ACGT".index(chrA[2499]) + 2) % 4]
    rows.append(f"chrA\t2500\t.\t{wrong}\t{'A' if wrong != 'A' else 'C'}")       # ref not in the genome
    rows.append("chrZ\t10\t.\tA\tG")                                              # chromosome not in the genome
    v = b.score_variants(read_vcf("\n".join(rows)), world["fasta"])
    assert list(v.ref_matches_genome) == [True, True, False, False]
    assert np.isfinite(v.loc[:1, ["mu_t1", "mu_t2", "sd_t1"]].to_numpy()).all()
    assert v.loc[2:, "mu_t1"].isna().all()
    assert list(v.tier) == ["review", "review", "ref allele not in genome", "ref allele not in genome"]
    assert set(v.top_track[:2]) <= {"t1", "t2"}


def test_cli_create_predict_score(ds_root, world, tmp_path, capsys):
    from regulome.cli import main
    ck = _train(ds_root, tmp_path / "r", 0)
    main(["bundle-create", str(tmp_path / "b"), "--checkpoints", str(ck), "--description", "cli test"])
    main(["predict-locus", str(tmp_path / "b"), "--genome", str(world["fasta"]), "--center", "chrA:1600",
          "-o", str(tmp_path / "p.npy"), "--device", "cpu"])
    assert np.load(tmp_path / "p.npy").shape == (SEQ_LEN // 32 - 2 * CROP, 2)
    from pyfaidx import Fasta
    ref = str(Fasta(str(world["fasta"]))["chrA"][1499]).upper()
    alt = "A" if ref != "A" else "C"
    main(["score-vcf", str(tmp_path / "b"), "--variant", f"chrA:1500 {ref}>{alt}", "--genome", str(world["fasta"]),
          "-o", str(tmp_path / "s.tsv"), "--device", "cpu"])
    import pandas as pd
    t = pd.read_csv(tmp_path / "s.tsv", sep="\t")
    assert len(t) == 1 and t.ref_matches_genome.iloc[0] and "sd_t1" not in t          # one seed: no spread
    assert "chrA:1500" in capsys.readouterr().out


def test_variant_tiers_and_validation(tmp_path):
    import pandas as pd

    from regulome.bundle import validate_tiers, variant_tiers
    rng = np.random.default_rng(0)
    n = 4000
    mu = rng.normal(0, 1, n)
    d = pd.DataFrame({"cell_type": "K562", "chrom": np.where(np.arange(n) < n // 2, "chr8", "chr9"),
                      "pos": np.arange(n) * 100_000 + 1, "ref": "A", "alt": "G",
                      "emVar": rng.random(n) < 0.02 + 0.3 * (np.abs(mu) > 1.6)})
    d.to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    deltas = np.stack([mu + rng.normal(0, 0.01, n) for _ in range(3)])[..., None]
    np.savez(tmp_path / "z.npz", deltas=deltas, tracks=np.array(["dnase"]), chrom=d.chrom.to_numpy(),
             pos=d.pos.to_numpy(), ref=d.ref.to_numpy(), alt=d.alt.to_numpy())
    t = variant_tiers(tmp_path / "t.tsv", tmp_path / "z.npz")
    assert t["n"] == n // 2 and t["high"] > t["review"] > 0
    assert t["emvar_rate"]["high"] > t["emvar_rate"]["review"] > t["emvar_rate"]["low"]
    v = validate_tiers(tmp_path / "t.tsv", tmp_path / "z.npz", t, sets=(("K562", "chr9"),), n_boot=100)
    r = v["K562 chr9"]
    assert r["n"] == n // 2 and r["high"]["emvar_rate"] > 3 * r["low"]["emvar_rate"]
    assert r["high"]["ci"][0] <= r["high"]["emvar_rate"] <= r["high"]["ci"][1]
