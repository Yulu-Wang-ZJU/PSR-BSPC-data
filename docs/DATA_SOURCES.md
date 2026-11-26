# Data sources

| Data | Official source | Study use |
|---|---|---|
| Coagulation | [SYBORGS-Lab/Viscoelastic-Clot-Model](https://github.com/SYBORGS-Lab/Viscoelastic-Clot-Model); [Ghetmiri et al.](https://doi.org/10.1038/s41467-023-44231-w) | 44 curves; dissipation modulus |
| BIDMC PPG and Respiration | [PhysioNet version 1.0.0](https://physionet.org/content/bidmc/1.0.0/) | 51 recordings; heart rate, pulse rate, respiratory rate and oxygen saturation |
| VitalDB | [Official dataset portal](https://vitaldb.net/dataset/); [Lee et al.](https://doi.org/10.1038/s41597-022-01411-5) | 1,493 cases; heart rate, oxygen saturation, end-tidal carbon dioxide and mean arterial pressure |

Download recordings from the providers and follow their access and reuse terms. The raw recordings are not mirrored here. Use `protocol/dataset_membership.json` and `protocol/main_folds.json` to identify the evaluated records and splits. The paired DAM membership files describe its separate cohorts. See [PREPROCESSING.md](../protocol/PREPROCESSING.md) for preparation.
