"""Convert the two papers' shipped certificates into lasertensor's bundled data.

Usage: python scripts/build_bundled.py /path/to/tensor-geometry-public/papers
Reads only; writes src/lasertensor/data/*. Every converted certificate is
verified before it is written.
"""
import json
import shutil
import sys
from pathlib import Path

from lasertensor.laser.certificate import cw2_to_W, from_paper_run, save_certificates
from lasertensor.laser.family import LaserFamily
from lasertensor.laser.verify import verify

papers = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "src" / "lasertensor" / "data"
P1 = papers / "01-w-rate" / "compute" / "legall"
P2 = papers / "02-small-tensor-spectrum" / "compute"
T1 = "w-rate-v1 (papers/01-w-rate/compute/legall/cw_certificates.json)"
T2 = "spectrum-v1 (papers/02-small-tensor-spectrum/compute/{})"

certs = []
for run in json.loads((P1 / "cw_certificates.json").read_text()):
    c = from_paper_run(run, LaserFamily.CW(run["q"]), T1)
    certs.append(c)
    if run["q"] == 2:
        certs.append(cw2_to_W(c))
for run in json.loads((P2 / "cw_certificates.json").read_text()):
    certs.append(from_paper_run(run, LaserFamily.CW(run["q"]), T2.format("cw_certificates.json")))
for run in json.loads((P2 / "truncated_cert.json").read_text()):
    certs.append(from_paper_run(run, LaserFamily.truncated(run["q"]), T2.format("truncated_cert.json")))
for c in certs:
    r = verify(c)
    assert r.ok, (c.family.name, c.rho, r.error)
save_certificates(certs, out / "certificates.json.gz")
shutil.copy(P2 / "support_cert.json", out / "support_cert.json")
shutil.copy(P2 / "catalogue.csv", out / "catalogue.csv")
print(len(certs), "certificates written to", out)
