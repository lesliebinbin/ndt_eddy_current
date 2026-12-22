# Ferroscope 308 / Adept Pro 3.4.0: local data reference

The two screenshot title bars identify Adept Pro. The inspection report identifies Russell Ferroscope 308 and remote field testing. [Russell's brochure](https://www.russelltech.com/Portals/0/Documents/Products/Remote-Field-Technology/FERROSCOPE%20308%20brochure.pdf) describes the hardware and software. The layout below is inferred from this snapshot, without a vendor format specification.

## Snapshot

For recursive folder imports and exact round-trip checks see [Local LanceDB archive](lancedb.md). The database is derived; keep this snapshot intact.

`data/raw/` holds 4 FER containers, 5 ASCII TLS tube lists, 2 JPEG screenshots, one Jet 4 MDB and one DOC. FER alone supplies input arrays. `data/trial/` holds inspection.h5, per-inspection index.csv and per-pull NPZ, two example CSVs and plots, comparison figures and comparison.csv, plus the exported Access tables in report/. Check all copied bytes from `data/` with `sha256sum --quiet -c SHA256SUMS`.

| Inspection | Listed | Recorded tubes | Pulls | Frames |
|---|---:|---:|---:|---:|
| 2ND PASS FRONT LEFT | 146 | 145 | 146 | 55591 |
| 2ND PASS FRONT RIGHT | 146 | 145 | 146 | 83050 |
| 3RD PASS REAR LEFT | 96 | 18 | 18 | 9954 |
| 3RD PASS REAR RIGHT | 100 | 28 | 28 | 18258 |

Front left A06-01 and front right A08-13 have repeat pulls. Front right A09-05 spans two blocks. Tube names recur across inspections. Use inspection, tube and pull as a composite key. Listed tubes without measurements have `recorded=False` in HDF5.

## Reader assumptions

Little endian. Offset 9 holds the first block pointer. Walk the linked blocks using absolute offsets. `USRDEFDB` payloads contain tube records (supported names A/C plus two digits, dash and two digits) and channel records. `F308CHAN` has a 262-byte header; offsets 20, 24, 28 hold first index, last index (inclusive), and tube record ID. Last block ends before display settings. One frame = 1 status byte + 12 signed int16 values. Nonzero flags sometimes coincide with extreme counts; meanings unverified.

Channel order: Abs1, Abs2, Diff A1_A2, each at 40 then 80 Hz. Screenshots agree; the Word report says 100/200 Hz. Excitation frequency differs from the estimated 15 frames/s. Do not assume constant spatial speed. Phase of Abs1 80 Hz at front left A01-04 index 237 and rear left A02-02 index 280 rounds to the screen readings 108.4° and 72.6°, and `(180/π)·ln|z|` rounds to 416.5 and 374.6, matching both Adept Pro status bars. This confirms the complex voltage-phasor `z = X + iY` representation.

## Verified `VIEWDEF ` trailer & RFT physics notes

The `.fer` trailer directory (`JOBDETLS`, `VIEWDEF `, `RPT_MEAS`, `DIS_MEAS`, `TUBESPEC`) stores Adept Pro's display configuration in `VIEWDEF ` as ASCII CSV, decoded via `read_fer_metadata(path)` in `src/my_pytorch_extension/fer.py`:

- **Modality:** These acquisitions are **Remote Field Testing (RFT)** on ferromagnetic tubes at 40/80 Hz (through-wall indirect coupling, voltage-plane phase & log-amplitude), not conventional kHz near-surface Eddy Current Testing (ECT).
- **Voltage scale:** `VIEWDEF ` records `0.152588 mV/count` = `5000 / 32768 mV/count` (±5 V full-scale signed `int16`), verified against the Adept Pro strip-chart mV/div ticks on both screenshots.
- **File-level nominal `(X₀, Y₀)` & display rotation:** `VIEWDEF ` stores the exact `(X₀, Y₀)` counts of the last-saved "Set Nominal" sample in that file (for displayed tracks `Abs1` 40/80 Hz and `Diff A1_A2` 40/80 Hz; `Abs2` is not displayed) plus display-only rotations (`270°`, `180°`). Because operators can re-click "Set Nominal" per tube interactively in Adept Pro, per-pull nominalization should use a per-pull reference (e.g. gated unflagged median `z_ref`) rather than the single file-level `VIEWDEF ` point.
- **Non-redundancy of `Diff A1_A2`:** Raw `Abs1 - Abs2` does not reproduce `Diff A1_A2` (median correlation 0.16 at 40 Hz, 0.01 at 80 Hz); even a per-pull complex affine fit `c0 + c1·Abs1 + c2·Abs2` has 10th-percentile $R^2$ of 0.35 (40 Hz) and 0.66 (80 Hz). Retain `Diff A1_A2` when localized flaw sensitivity is needed.
- **Still unresolved:** True axial distance / pull speed, wall-loss calibration curve, and instrument hardware filtering.

HDF5 path: `inspections/<inspection>/<tube>/pull_<number>`. Datasets: `xy` [L,6,2] int16, `flags` [L], `phase_deg` and `magnitude_counts` [L,6]. Attributes include start/end sample gates, record ID, timestamp and first block. The trial retains frames outside the gates. `Report.mdb` contains 0 Indication rows, 0 tblAttributes rows and 3 GeneralInfo rows. Labels are unknown. The aggregate DOC summary covers more tubes than the supplied files.
