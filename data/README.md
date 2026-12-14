# Data

The datasets are public and are not redistributed in this repository. Download them from their providers and
place them as follows:

```
data/
├── Train_Test_Network.csv          # TON_IoT Network (Train_Test_datasets/Train_Test_Network_dataset)
├── cicids2017_corrected/           # corrected CICIDS2017, one CSV per weekday
│   ├── monday.csv
│   ├── tuesday.csv
│   ├── wednesday.csv
│   ├── thursday.csv
│   └── friday.csv
└── ctu13/
    ├── 9.binetflow                 # CTU-Malware-Capture-Botnet-50
    ├── 10.binetflow                # CTU-Malware-Capture-Botnet-51
    └── 11.binetflow                # CTU-Malware-Capture-Botnet-52
```

| Dataset | Source |
|---|---|
| TON_IoT Network | UNSW Canberra, https://research.unsw.edu.au/projects/toniot-datasets |
| Corrected CICIDS2017 | DistriNet (Engelen et al., 2021), https://downloads.distrinet-research.be/WTMC2021 |
| CTU-13 | Stratosphere Lab, https://mcfp.felk.cvut.cz/publicDatasets/ (scenario 9 = Botnet-50, 10 = Botnet-51, 11 = Botnet-52) |

Notes:

* The TON_IoT `Train_Test_Network.csv` release used in the paper has 211,043 records and **no timestamp column**;
  the loader therefore removes exact duplicates and uses a stratified per-class split.
* For CTU-13, rename the labeled bidirectional NetFlow file of each scenario to `<scenario>.binetflow`.
  Unlabeled *Background* flows are removed by the loader.
