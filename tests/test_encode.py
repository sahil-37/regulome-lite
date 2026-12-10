"""Selection rules on hand-made ENCODE records (no network)."""
import pytest

from regulome.encode import choose_experiment, choose_peaks, choose_signal, file_row

DEFAULT = "/analyses/NEW/"


def exp(acc, errors=0, noncompliant=0, reps=2, released="2020-01-01"):
    return {"accession": acc, "date_released": released,
            "audit": {"ERROR": [{}] * errors, "NOT_COMPLIANT": [{}] * noncompliant},
            "replicates": [{"biological_replicate_number": i + 1} for i in range(reps)]}


def f(acc, fmt="bigWig", ot="fold change over control", reps=(1, 2), analysis=DEFAULT, assembly="GRCh38",
      status="released", size=100, preferred=None):
    d = {"accession": acc, "file_format": fmt, "output_type": ot, "biological_replicates": list(reps),
         "analyses": [{"@id": analysis}], "assembly": assembly, "status": status, "file_size": size,
         "md5sum": "x", "href": f"/files/{acc}/@@download/{acc}.{fmt}"}
    if preferred is not None:
        d["preferred_default"] = preferred
    return d


def test_experiment_ranking_order():
    # errors beat non-compliance beat replicate count beat recency
    assert choose_experiment([exp("A", errors=1), exp("B", noncompliant=3)])["accession"] == "B"
    assert choose_experiment([exp("A", noncompliant=1), exp("B", reps=1)])["accession"] == "B"
    assert choose_experiment([exp("A", reps=2), exp("B", reps=3)])["accession"] == "B"
    assert choose_experiment([exp("A", released="2012-01-01"),
                              exp("B", released="2016-05-01")])["accession"] == "B"
    with pytest.raises(LookupError):
        choose_experiment([])


def test_signal_pooled_from_default_analysis_only():
    e = {"accession": "E", "default_analysis": DEFAULT, "files": [
        f("REP1", reps=(1,)),
        f("POOLED", reps=(1, 2)),
        f("OLD_POOLED", reps=(1, 2), analysis="/analyses/OLD/", size=999),
        f("HG19", reps=(1, 2), assembly="hg19", size=999),
        f("REVOKED", reps=(1, 2), status="revoked", size=999),
        f("PVAL", ot="signal p-value", reps=(1, 2), size=999),
    ]}
    assert choose_signal(e, "fold change over control")["accession"] == "POOLED"
    with pytest.raises(LookupError):
        choose_signal(e, "raw signal")


def test_peaks_prefers_flagged_then_priority():
    e = {"accession": "E", "default_analysis": DEFAULT, "files": [
        f("PSEUDO", fmt="bed", ot="pseudoreplicated peaks"),
        f("IDR", fmt="bed", ot="IDR thresholded peaks"),
        f("RANKED", fmt="bed", ot="IDR ranked peaks", preferred=True),   # flagged but not a peak set we use
    ]}
    assert choose_peaks(e)["accession"] == "IDR"
    e["files"].append(f("FLAGGED", fmt="bed", ot="pseudoreplicated peaks", preferred=True))
    assert choose_peaks(e)["accession"] == "FLAGGED"
    assert choose_peaks({"accession": "E", "default_analysis": DEFAULT, "files": []}) is None


def test_file_row():
    e = {"accession": "ENCSR1", "assay_title": "TF ChIP-seq", "target": {"label": "CTCF"},
         "lab": {"title": "Some Lab"}}
    r = file_row(f("ENCFF1"), "ctcf", "signal", e)
    assert r["url"] == "https://www.encodeproject.org/files/ENCFF1/@@download/ENCFF1.bigWig"
    assert (r["target"], r["biological_replicates"], r["analysis"]) == ("CTCF", "1,2", DEFAULT)
