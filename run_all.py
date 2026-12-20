"""Jalankan notebook satu per satu dan simpan outputnya di tempat.  Pemakaian: python run_all.py [01 03 04 02]"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(__file__).resolve().parent / "notebooks"
for number in sys.argv[1:] or ["01", "03", "04", "02"]:
    path = next(NB.glob(number + "_*.ipynb"))
    nb = nbformat.read(path, as_version=4)
    start = time.time()
    print("mulai", path.name, flush=True)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NB)}},
                            on_cell_executed=lambda **_: nbformat.write(nb, path))
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    print(f"selesai {path.name} ({(time.time() - start) / 60:.1f} menit)", flush=True)
