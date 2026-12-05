"""Build D:/Lumina-Engine37.zip (whole workspace incl. build outputs) and copy it to E:.

usage: python bench/pack37.py [--dry] [--no-copy]
"""
import argparse
import os
import shutil
import sys
import time
import zipfile

SRC = r"D:\Lumina-Engine"
OUT = r"D:\Lumina-Engine37.zip"
COPY = r"E:\Lumina-Engine37.zip"
SKIP_NAMES = {"Lumina-Engine37.zip"}
SKIP_DIRS = {"__pycache__"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-copy", action="store_true", help="only write the D: archive, do not copy to E:")
    a = ap.parse_args()

    total = 0
    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f in SKIP_NAMES:
                continue
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    print(f"input: {total/2**20:.0f} MiB", flush=True)
    if a.dry:
        return 0

    if os.path.exists(OUT):
        os.remove(OUT)

    t0 = time.time()
    written = 0
    files_done = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for root, dirs, files in os.walk(SRC):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                if f in SKIP_NAMES:
                    continue
                p = os.path.join(root, f)
                arc = os.path.relpath(p, SRC).replace("\\", "/")
                try:
                    z.write(p, "Lumina-Engine/" + arc)
                    written += os.path.getsize(p)
                    files_done += 1
                except OSError as e:
                    print("skip", p, e, flush=True)
                    continue
                if files_done % 500 == 0:
                    el = time.time() - t0
                    print(f"  {written/2**20:.0f}/{total/2**20:.0f} MiB "
                          f"({100*written/max(total,1):.0f}%), {files_done} files, {el:.0f}s", flush=True)

    size = os.path.getsize(OUT)
    print(f"zip: {size/2**20:.0f} MiB, {files_done} files, {time.time()-t0:.0f}s", flush=True)

    if a.no_copy:
        print("skipping the E: copy (--no-copy)", flush=True)
        return 0

    free = shutil.disk_usage("E:\\").free
    if size > free:
        print(f"ERROR: E: has {free/2**20:.0f} MiB free, zip is {size/2**20:.0f} MiB")
        return 1
    shutil.copyfile(OUT, COPY)
    print(f"copied to {COPY} ({os.path.getsize(COPY)/2**20:.0f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
