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

Channel order: Abs1, Abs2, Diff A1_A2, each at 40 then 80 Hz. Screenshots agree; the Word report says 100/200 Hz. Excitation frequency differs from the estimated 15 frames/s. Do not assume constant spatial speed. Phase of Abs1 80 Hz at front left A01-04 index 237 and rear left A02-02 index 280 rounds to the screen readings 108.4° and 72.6°. Both use zero-based indices from the full pull. This supports X+iY for that channel. Calibration, filtering, relative display reference, true distance and wall loss remain unresolved.

HDF5 path: `inspections/<inspection>/<tube>/pull_<number>`. Datasets: `xy` [L,6,2] int16, `flags` [L], `phase_deg` and `magnitude_counts` [L,6]. Attributes include start/end sample gates, record ID, timestamp and first block. The trial retains frames outside the gates. `Report.mdb` contains 0 Indication rows, 0 tblAttributes rows and 3 GeneralInfo rows. Labels are unknown. The aggregate DOC summary covers more tubes than the supplied files.
