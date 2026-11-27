# An Intrusion Detection System using Deep Learning models on the UNSW-NB15 dataset

A deep-learning intrusion detection system (IDS) for Industrial IoT (IIoT) networks, my CSE300 mini project
(report: [C7_Batch_Mini_Project_CSE300.pdf](C7_Batch_Mini_Project_CSE300.pdf)).

IIoT networks depend on the networks they exchange data over, which makes them easy targets. Existing IDS approaches
generalise poorly and raise many false alarms. This project compares CNN, LSTM and hybrid CNN + LSTM models on the
[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) benchmark, for binary (normal vs. attack) and
multi-class (attack category) detection.

## Notebooks

All in [`An Intrusion Detection System/`](<An Intrusion Detection System>):

| Notebook | What it does | Saved result |
|----------|--------------|--------------|
| `UNSW_Preprocessing .ipynb` | Merges the training and testing sets, drops rows with no `service`, one-hot encodes the categorical features, min-max scales, keeps the features whose correlation with the label is above 0.3, and writes `bin_data.csv` and `multi_data.csv` | |
| `UNSW__CNN__Binary_Class.ipynb` | 1-D CNN, binary | accuracy 0.96 |
| `UNSW__CNN__Multi__Class.ipynb` | 1-D CNN, multi-class | test accuracy 0.95 |
| `UNSW__LSTM__Binary__Class.ipynb`, `UNSW__LSTM-Binary.ipynb` | LSTM, binary | accuracy 0.96 |
| `UNSW__LSTM__Multi__Class.ipynb` | LSTM, multi-class | |
| `UNSW__CNN-LSTM__Binary&Multi__Class.ipynb` | Hybrid Conv1D + LSTM, binary and multi-class | |

`plot.py` draws the training curves. `best_model_cnn.h5` and `lstm_best_model.h5` are saved models, and
`le1_classes.npy` holds the attack-category label encoder's classes.

## Data

`NUSW-NB15_features.csv`, `UNSW_NB15_testing-set.csv` and the preprocessed `bin_data.csv` / `multi_data.csv` are
included. `UNSW_NB15_training-set.csv` isn't (it's large): download it from the
[UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) to rerun the preprocessing.

## Run it

```bash
pip install tensorflow keras pandas numpy scikit-learn matplotlib jupyter
cd "An Intrusion Detection System"
jupyter notebook
```

The CNN multi-class notebook reads from `/content/` (Google Colab). Change that path to run it locally.

## Licence

MIT, see [LICENSE](LICENSE).
