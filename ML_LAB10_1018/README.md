# Machine Learning — Lab 10

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Course:** Machine Learning Lab
**Topic:** RNN, GRU and LSTM — Sentiment Analysis on IMDB

---

## Folder Structure

```
ML_LAB10_1018/
├── Dataset/
│   ├── imdb.npz                  (the 50,000 IMDB reviews)
│   └── imdb_word_index.json      (word -> number mapping)
│
├── Classwork/
│   ├── 01_rnn_gru_lstm_sentiment.py
│   └── Plots/
│
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
cd Classwork
python3 01_rnn_gru_lstm_sentiment.py
```

Paths are relative, so nothing needs editing. Plots save into `Plots/`
automatically as well as appearing on screen.

---

## What it covers

All the code from the slides, in order:

1. Imports and a fixed random seed
2. Load IMDB — 25,000 training and 25,000 testing reviews, top 10,000 words
3. Pad or cut every review to 200 tokens, then split off 5,000 for validation
4. One `build_model()` function that builds **SimpleRNN**, **GRU** or **LSTM** —
   same embedding, same 64 units, same output layer, so the comparison is fair
5. Train all three with early stopping (`patience=3`, best weights restored)
   and evaluate each on the unseen test set
6. Comparison table and bar chart
7. Training vs validation curves for accuracy and loss
8. Classification report and confusion matrix for each model
9. A `predict_sentiment()` function that turns new text into word numbers
10. Predictions on four sample reviews plus one of your own

---

## Results

Every number below is the real output from running this script.

| Model | Epochs Run | Test Loss | Test Accuracy |
|---|---|---|---|
| SimpleRNN | 6 | 0.4210 | 82.30% |
| GRU | 4 | 0.3382 | 85.76% |
| LSTM | 5 | 0.3290 | **86.66%** |

Early stopping cut every model short of the 15 epochs allowed — the
validation loss started rising while the training loss was still falling,
which is exactly the overfitting point the callback is there to catch.

The slides report GRU 86.45%, LSTM 86.36% and SimpleRNN 83.20%. The pattern
here is the same: the two gated cells land within a percent of each other and
sit roughly **4% above SimpleRNN**.

**Per-class scores (F1):**

| Model | Negative | Positive |
|---|---|---|
| SimpleRNN | 0.82 | 0.83 |
| GRU | 0.86 | 0.86 |
| LSTM | 0.86 | 0.87 |

**Why the gated cells win:** a SimpleRNN keeps everything in one hidden state
that is rewritten at every word, so by the end of a 200-token review the
opening sentences have largely faded. GRU and LSTM add gates that decide what
to keep and what to drop, so an early *"this was terrible"* is still in memory
when the last word arrives.

**A nice illustration from the predictions:** on the short review
*"I really enjoyed this movie"*, GRU and LSTM both answer **Positive** while
SimpleRNN answers **Negative** — the weaker cell gets a plain sentence wrong
that both gated cells handle. On the four longer sample reviews all three
models agree and all three are correct.

---

## Notes

- **Runtime:** this is the slow lab. Three recurrent networks are trained one
  after another, up to 15 epochs each on 20,000 reviews. On a laptop CPU the
  whole script takes roughly **10 to 25 minutes**. That is normal for
  recurrent networks — nothing is stuck. Keras prints a progress bar for every
  epoch so you can watch it move.
- The slides use **seaborn** for the confusion matrix heatmaps. matplotlib is
  used here instead, so seaborn does not need to be installed.
- `imdb.npz` and `imdb_word_index.json` are bundled in `Dataset/`. The script
  copies them into the Keras cache folder on startup, so it runs without an
  internet connection. If Keras has already downloaded them, the bundled
  copies are simply ignored.
- `tensorflow` is required: `pip install tensorflow`. If pip refuses with
  "externally-managed-environment", use
  `pip3 install --break-system-packages tensorflow`.
