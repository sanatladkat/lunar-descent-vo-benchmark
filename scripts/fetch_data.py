"""Download the public inputs into $LVO_ROOT and check them against the
SHA-256 sums of the files used for the published results.

    python scripts/fetch_data.py            # everything (~1.3 GB)
    python scripts/fetch_data.py --verify   # only check files already present
"""
import hashlib
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lvo import paths as P  # noqa: E402

FILES = [  # (url, destination, sha256)
    ("https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004714/scarp_1080p30_prores.mov",
     P.VIDEO, "476bb2c46b74c14b78573b88f5d08ab7fa80c0c8f27f2396da899078dab530e2"),
    ("https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO17/NAC_DTM_APOLLO17.TIF",
     P.DTM, "3f7b5bb5a5c2ca62a0227e9e9444cf354048d038fe624a49a08d9e13d473392e"),
]
REPOS = [  # (zip url, extracted folder name)
    ("https://github.com/magicleap/SuperGluePretrainedNetwork/archive/refs/heads/master.zip",
     "SuperGluePretrainedNetwork-master"),
    ("https://github.com/verlab/accelerated_features/archive/refs/heads/main.zip",
     "accelerated_features-main"),
]
WEIGHTS = {  # path under $LVO_ROOT/weights -> sha256 of the file used
    "SuperGluePretrainedNetwork-master/models/weights/superpoint_v1.pth":
        "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    "SuperGluePretrainedNetwork-master/models/weights/superglue_outdoor.pth":
        "2f5f5e9bb3febf07b69df633c4c3ff7a17f8af26a023aae2b9303d22339195bd",
    "accelerated_features-main/weights/xfeat.pt":
        "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print("downloading", url, flush=True)
    urllib.request.urlretrieve(url, dest + ".part")
    os.replace(dest + ".part", dest)


def main(verify_only=False):
    ok = True
    for url, dest, want in FILES:
        if not os.path.exists(dest) and not verify_only:
            get(url, dest)
        ok &= check(dest, want)
    for url, name in REPOS:
        target = os.path.join(P.WEIGHTS, name)
        if not os.path.isdir(target) and not verify_only:
            z = target + ".zip"
            get(url, z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(P.WEIGHTS)
            os.remove(z)
    for rel, want in WEIGHTS.items():
        ok &= check(os.path.join(P.WEIGHTS, rel), want)
    print("all inputs match" if ok else "MISMATCH: results may differ from the published ones")
    return 0 if ok else 1


def check(path, want):
    if not os.path.exists(path):
        print("missing ", path)
        return False
    got = sha256(path)
    print("ok      " if got == want else "DIFFERS ", path)
    return got == want


if __name__ == "__main__":
    sys.exit(main("--verify" in sys.argv))
