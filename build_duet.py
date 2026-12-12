"""
build_duet.py
Generates the DUET-ISAC benchmark: for each of the 53 BIDMC records, the sanitised 52-subcarrier CSI at 100 Hz,
the reference PPG, the downlink capacity per subcarrier at 1 Hz and descriptive channel ground truth.
Set BIDMC_DIR to the unpacked PhysioNet release (bidmc-ppg-and-respiration-dataset-1.0.0).
"""
import os
import numpy as np
import radio_sim as rs
import duet_sim as ds

RAW = os.environ.get("BIDMC_DIR", "bidmc-ppg-and-respiration-dataset-1.0.0")
OUT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "duet")
os.makedirs(OUT, exist_ok=True)

if __name__ == "__main__":
    for sid in range(1, 54):
        p = os.path.join(OUT, f"duet{sid:02d}.npz")
        if os.path.exists(p):
            continue
        ppg, ecg, resp, meta = rs.load_record(RAW, f"bidmc{sid:02d}")
        np.savez_compressed(p, **ds.simulate_duet(ppg, ecg, resp, sid))
        print(f"bidmc{sid:02d} done", flush=True)
