"""Download CRU TS 4.08 NetCDF variables with resume + validation.

Variables needed: pre (precipitation), tmp (temperature) - for PET via
Thornthwaite and SPEI fallback. CRU PET file (pet) is an alternative that
skips the temperature step entirely if present.
"""
import os
import subprocess
import sys
import time

OUT = "/home/ubuntu/west-africa-climate/data/raw"
BASE = "https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.08/cruts.2406270035.v4.08"
FILES = {
    "pre": f"{BASE}/pre/cru_ts4.08.1901.2023.pre.dat.nc.gz",
    "tmp": f"{BASE}/tmp/cru_ts4.08.1901.2023.tmp.dat.nc.gz",
    "pet": f"{BASE}/pet/cru_ts4.08.1901.2023.pet.dat.nc.gz",
}


def download(var):
    path = os.path.join(OUT, f"cru_ts4.08.1901.2023.{var}.dat.nc.gz")
    if os.path.exists(path) and subprocess.run(
            ["gzip", "-t", path], capture_output=True).returncode == 0:
        print(f"[{var}] already complete")
        return True
    for attempt in range(6):
        subprocess.run(
            ["curl", "-s", "-C", "-", "--max-time", "300", "--retry", "3",
             "-o", path, FILES[var]], check=False)
        if subprocess.run(["gzip", "-t", path], capture_output=True).returncode == 0:
            print(f"[{var}] complete ({os.path.getsize(path)/1e6:.0f} MB)")
            return True
        print(f"[{var}] attempt {attempt+1} incomplete, resuming...")
        time.sleep(3)
    print(f"[{var}] FAILED", file=sys.stderr)
    return False


if __name__ == "__main__":
    targets = sys.argv[1:] or list(FILES)
    os.makedirs(OUT, exist_ok=True)
    ok = all(download(v) for v in targets)
    sys.exit(0 if ok else 1)
