# Machine Learning — Lab 09

**Name:** ARSHENOOR
**Registration No.:** 23-NTU-CS-1018
**Section:** BSCS 7th A
**Course:** Machine Learning Lab
**Topic:** Neural Networks, Activation Functions and Hyperparameter Search

---

## Folder Structure

```
ML_LAB9_1018/
├── Dataset/
│   ├── diabetes.csv        (Activity 1 — Pima Indians Diabetes)
│   ├── train.csv           (Activity 2 — Mobile Price Classification)
│   └── heart.csv           (Activity 3 — Heart Disease)
│
├── Activities/
│   ├── activity1.py
│   ├── activity2.py
│   ├── activity3.py
│   └── Plots/
│
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
cd Activities
python3 activity1.py
python3 activity2.py
python3 activity3.py
```

All three datasets are included. Paths are relative, so nothing needs editing.
Plots save into `Plots/` automatically as well as appearing on screen.

---

## Activity 1 — Compare Activation Functions

**Dataset:** diabetes.csv (768 patients, 8 medical features, target `Outcome`)

Steps: load and check class counts, replace the zeros that really mean
"missing" in Glucose, BloodPressure, SkinThickness, Insulin and BMI with the
column median, split 80/20 with stratify, scale (fitting the scaler on the
training half only), then build a network with a `Dense(16)` hidden layer and
one sigmoid output neuron trained with `binary_crossentropy`.

Each of the four activations is run three times with different seeds and
averaged, because a single run mixes the activation's real effect with the
luck of the random starting weights.

Zeros replaced: Glucose 5, BloodPressure 35, SkinThickness 227, Insulin 374,
BMI 11.

| Activation | Seed 1 | Seed 42 | Seed 123 | Average |
|---|---|---|---|---|
| tanh | 0.7273 | 0.7208 | 0.7273 | **0.7251** |
| relu | 0.7338 | 0.7208 | 0.7013 | 0.7186 |
| sigmoid | 0.7143 | 0.7143 | 0.7208 | 0.7165 |
| leaky_relu | 0.7208 | 0.7208 | 0.7013 | 0.7143 |

All four land within about 1% of each other. The test set holds 154 patients,
so one patient is worth 0.0065 accuracy and the whole spread is under two
patients — no bigger than the swing a single activation shows across seeds.
On a small, noisy medical table the hidden activation is not what limits the
accuracy; the overlap between diabetic and non-diabetic patients is.

## Activity 2 — Grid Search vs Random Search

**Dataset:** train.csv (2000 phones, 20 features, `price_range` 0–3)

A network with four softmax output neurons is searched over 2 optimizers ×
2 activations × 2 neuron counts (16, 64) × 2 epoch counts = 16 combinations.
Grid search trains all 16 with 3-fold cross-validation (48 trainings); random
search samples only 5 (15 trainings). Both are timed with `time.time()`, and
the best model is then retrained and its confusion matrix drawn.

| Method | Models Trained | Best Settings | CV Accuracy | Test Accuracy | Time |
|---|---|---|---|---|---|
| Grid Search | 48 | adam / tanh / 64 / 30 epochs | 0.9413 | **0.9500** | 147.0 s |
| Random Search | 15 | adam / tanh / 64 / 30 epochs | 0.9413 | **0.9500** | 31.6 s |

**Did random search find the same settings? Yes** — exactly the same
combination, while training 15 models instead of 48 and taking about a fifth
of the time. That is the whole lesson of the activity: once the search space
grows beyond a handful of options, random search gets nearly all the benefit
for a fraction of the cost.

Reading the retrained model's confusion matrix: of the 20 phones it got
wrong, **all 20 landed in a neighbouring price band and none were sent two or
more bands away**. The mistakes sit on the boundaries, which makes sense — a
phone at the top of "medium" and one at the bottom of "high" have almost the
same specifications.

(Times depend on the machine; accuracy will be steady.)

## Activity 3 — Hyperband and Full Evaluation

**Dataset:** heart.csv (Heart Disease, 13 features, target 0/1)

Steps: count duplicate rows with `df.duplicated().sum()` and remove them,
split 80/20 with stratify, scale, then run keras-tuner **Hyperband** over
neurons (8–64 in steps of 8), activation (relu/tanh/sigmoid) and optimizer
(adam/sgd) with `max_epochs=30`.

The model Hyperband keeps may have been stopped after only a few epochs, so a
fresh model is retrained from scratch for the full 30 epochs with the winning
settings — the fix the lecture slides mention for Hyperband scoring badly.

It is then evaluated on accuracy, precision, recall, F1 and ROC-AUC with a
confusion matrix, and compared against the Lab 08 Random Forest on the same
split.

Hyperband settled on **56 neurons, tanh, adam** in 52.5 seconds.

| Metric | Neural Network | Random Forest (Lab 08) |
|---|---|---|
| Accuracy | 0.7869 | 0.7869 |
| Precision | 0.7632 | 0.7500 |
| Recall | 0.8788 | **0.9091** |
| F1-score | 0.8169 | 0.8219 |
| ROC-AUC | 0.8745 | 0.8766 |

**Which is better?** Neither, really. The Random Forest edges ROC-AUC by
0.0022 on a test set of 61 patients, where a single patient moves a score by
0.0164 — so they are tied on this split and another `random_state` could swap
the order. What matters more is the size of the data: the network has 841
weights to fit from 241 training rows, which is far too little for it to show
the advantage it would have on a larger dataset. For a table this size the
Random Forest is the more sensible choice — it trains in a second and needs
no tuning.

**Why removing duplicates matters:** a repeated row can land in the training
set and the test set at the same time. The model then sees the exact patient
it is later tested on, so the score measures memory rather than learning and
comes out far too high.

**Which error is worse:** a false negative tells a patient who *has* heart
disease that they are fine, so they go home untreated. A false positive only
sends a healthy patient for more tests. In a medical screening task the false
negative is clearly worse, so **recall** matters more than precision — and on
that measure the Random Forest (3 false negatives) just beats the network
(4 false negatives). In a real screening tool the threshold would be dropped
below 0.5 to catch more sick patients, accepting more false alarms for it.

---

## Notes

- `tensorflow`, `keras-tuner` and `scikeras` are needed on top of the usual
  libraries. If pip refuses with "externally-managed-environment", use
  `pip3 install --break-system-packages tensorflow keras-tuner scikeras`.
- **Runtime:** Activity 1 takes about a minute. Activity 2 is the slow one —
  48 trainings for grid search plus 15 for random search, so a few minutes.
  Activity 3's Hyperband search is quick because the dataset is small.
- The `heart.csv` included here is the authentic 303-row UCI Cleveland file.
  The Kaggle page linked in the slides hosts a 1025-row version, which is the
  same data with rows duplicated — that is exactly what task 1 asks you to
  detect and remove. The script reports and removes duplicates either way, so
  dropping the Kaggle file into `Dataset/` in place of this one works without
  any code change.
