# Dataset access and provenance

Source datasets are downloaded into `data/raw/` and are not committed. The
experiment-derived predictions omit experimental target/reference values and
molecular structures. The fixed split and reference-index files contain row
indices and sampling weights. To score predictions, obtain the registered source
and join its labels locally.

| Source | Exact artifact used | Provenance and terms |
| :--- | :--- | :--- |
| MNSol | The 2,486-row processed table released with MMHNN, commit `027c02e085316c985fb80adbae1d9932cf3d5ab2` | [MNSol source and terms](https://comp.chem.umn.edu/mnsol/), [official deposit](https://doi.org/10.13020/3eks-j059), [processed table source](https://github.com/invokerqwer/MMHNN). MNSol has separate academic/nonprofit and commercial conditions; obtain the necessary permission before use. |
| Solv@TUM | `solvatum.sdf`, commit `711f195c6de5b64a1f62da8d8e525773841bf82a` | [Official repository](https://github.com/hille721/solvatum), [deposit](https://doi.org/10.14459/2018mp1452571.001). Upstream CC-BY-SA-4.0. |
| CombiSolv-Exp | `SolProp_v1.2/Data/CombiSolv-Exp.xlsx` from SolProp v1.2 | [Versioned deposit](https://zenodo.org/records/5970538), [associated study](https://doi.org/10.1021/jacs.2c01768). The collection is CC-BY-4.0; retain attribution to underlying experimental sources. CompSol is selected using the workbook's source column. |
| dGsolvDB1 | `dGSolvDB1_curated.csv`, commit `ea9ca4eb87bed00df1d8243c8ea0badaa26bdf34` | [Curated source repository](https://github.com/jgethier/solvation-models). The upstream repository has a GPL-3.0 software license; experimental data retain their original source terms. |

The exact URLs and SHA-256 values are recorded in `configs/data_sources.json`.
The 2,486-row MNSol-derived artifact is not interchangeable with the original
3,037-record MNSol database. Its descriptor columns and row order are part of the
reproduction inputs. The processed table does not establish that every original
experimental-source right has been relicensed by the hosting repository.

For an independently obtained source file:

```bash
python scripts/fetch_data.py --dataset mnsol --import-file /path/to/authorized/mnsol.csv --accept-source-terms
```

The import fails on a different file hash. If HTTP ranges are unavailable, obtain
the official SolProp archive, extract the indicated workbook, and use
`--dataset combisolv --import-file ...`. Downloads are staged as `.part` files and
installed atomically only after verification. An interrupted acquisition can be
rerun; already verified source files are skipped.

Raw data, experimental labels, computed features, third-party source code, and
weights are outside the repository's MIT license. Consult their original terms
for redistribution and commercial use.

