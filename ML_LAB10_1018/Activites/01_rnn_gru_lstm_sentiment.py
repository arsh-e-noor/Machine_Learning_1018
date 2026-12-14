# ============================================================================
#  Name             : ARSHENOOR
#  Registration No. : 23-NTU-CS-1018
#  Section          : BSCS 7th A
#  Course           : Machine Learning Lab
#  Lab              : Lab 10  -  Class Work
# ============================================================================

import os
import shutil

# Keep TensorFlow's startup messages out of the output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "Dataset")
PLOT_DIR = os.path.join(BASE_DIR, "Plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# Keras looks for the IMDB files in its own cache folder and downloads them if
# they are missing. Copies are bundled in Dataset/, so they are placed in the
# cache first and the script then runs without an internet connection.
KERAS_CACHE = os.path.join(os.path.expanduser("~"), ".keras", "datasets")
os.makedirs(KERAS_CACHE, exist_ok=True)
for file_name in ["imdb.npz", "imdb_word_index.json"]:
    local_copy = os.path.join(DATA_DIR, file_name)
    cached_copy = os.path.join(KERAS_CACHE, file_name)
    if os.path.exists(local_copy) and not os.path.exists(cached_copy):
        shutil.copy(local_copy, cached_copy)
        print("Using the bundled copy of", file_name)

# ---------------------------------------------------------------------------
# 1. Import libraries and fix the random seed
# ---------------------------------------------------------------------------
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Input, Embedding, SimpleRNN, GRU, LSTM,
                                     Dense, Dropout)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

tf.keras.utils.set_random_seed(42)   # same results every run

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

# ---------------------------------------------------------------------------
# 2. Load the IMDB data (25,000 train + 25,000 test reviews)
# ---------------------------------------------------------------------------
vocab_size = 10000
max_length = 200

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ---------------------------------------------------------------------------
# 3. Pad or cut every review to 200 tokens, then hold out validation data
# ---------------------------------------------------------------------------
X_train = pad_sequences(X_train, maxlen=max_length, padding='post')
X_test = pad_sequences(X_test, maxlen=max_length, padding='post')

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)


# ---------------------------------------------------------------------------
# 4. One function builds any of the three models
#
#  All three share the same embedding, the same 64 units and the same output
#  layer, so the only thing that changes is the recurrent cell. That is what
#  makes the comparison fair.
# ---------------------------------------------------------------------------
def build_model(model_type):
    model = Sequential()
    model.add(Input(shape=(max_length,), dtype='int32'))
    model.add(Embedding(vocab_size, 64, mask_zero=True))

    if model_type == "SimpleRNN":
        model.add(SimpleRNN(64))        # 64 recurrent units
    elif model_type == "GRU":
        model.add(GRU(64))
    elif model_type == "LSTM":
        model.add(LSTM(64))
    else:
        raise ValueError("Unknown model type")

    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model


# ---------------------------------------------------------------------------
# 5. Train each model on its own and test it on the unseen test set
# ---------------------------------------------------------------------------
models = {}
histories = {}
results = []

for name in ["SimpleRNN", "GRU", "LSTM"]:
    print("\n" + "=" * 70)
    print("Training:", name)
    print("=" * 70)

    model = build_model(name)
    model.summary()

    early_stop = EarlyStopping(monitor='val_loss', patience=3,
                               restore_best_weights=True)

    history = model.fit(X_train, y_train, epochs=15, batch_size=64,
                        validation_data=(X_val, y_val),
                        callbacks=[early_stop], verbose=1)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    models[name] = model
    histories[name] = history
    results.append({"Model": name,
                    "Test Loss": loss,
                    "Test Accuracy (%)": accuracy * 100})

    print("\n{} finished after {} epochs. Test accuracy: {:.2f}%".format(
        name, len(history.history['loss']), accuracy * 100))

# ---------------------------------------------------------------------------
# 6. Compare the models
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)
print()

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))

plt.figure(figsize=(8, 5))
bars = plt.bar(results_df['Model'], results_df['Test Accuracy (%)'], color="teal")
for bar, value in zip(bars, results_df['Test Accuracy (%)']):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 1.2,
             "{:.2f}%".format(value), ha="center", fontweight="bold")
plt.title('SimpleRNN vs GRU vs LSTM')
plt.ylabel('Test Accuracy (%)')
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_model_comparison.png"), dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 7. Training and validation curves for each model
#
#  The gap between the two lines is the thing to look at. Once the validation
#  loss turns upward while the training loss keeps falling, the model has
#  started memorising the training reviews - that is where early stopping
#  steps in.
# ---------------------------------------------------------------------------
for name, history in histories.items():
    for metric in ['accuracy', 'loss']:
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], marker="o", label='Training')
        plt.plot(history.history['val_' + metric], marker="o", label='Validation')
        plt.title(name + ' ' + metric.capitalize())
        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(
            PLOT_DIR, "02_{}_{}.png".format(name.lower(), metric)), dpi=120)
        plt.show()

# ---------------------------------------------------------------------------
# 8. Precision, recall, F1 and confusion matrix for each model
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("EVALUATION ON THE TEST SET")
print("=" * 70)

for name, model in models.items():
    y_pred = (model.predict(X_test, verbose=0) >= 0.5).astype(int).ravel()

    print("\nClassification Report:", name)
    print(classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=['Negative', 'Positive'],
                                zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    # matplotlib version of the slide's sns.heatmap
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(cm, cmap='Blues')
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, format(value, 'd'), ha='center', va='center',
                fontsize=14,
                color='white' if value > cm.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['Negative', 'Positive'])
    ax.set_yticks([0, 1], ['Negative', 'Positive'])
    ax.set_title(name + ' Confusion Matrix')
    ax.set_xlabel('Predicted Sentiment')
    ax.set_ylabel('Actual Sentiment')
    fig.colorbar(image)
    plt.tight_layout()
    plt.savefig(os.path.join(
        PLOT_DIR, "03_{}_confusion_matrix.png".format(name.lower())), dpi=120)
    plt.show()


# ---------------------------------------------------------------------------
# 9. Turn new text into word numbers and predict
#
#  The IMDB word index starts at 1, and Keras shifts every index up by 3 to
#  leave room for: 0 = padding, 1 = start of review, 2 = unknown word.
# ---------------------------------------------------------------------------
word_index = imdb.get_word_index()


def predict_sentiment(text, model):
    words = tf.keras.preprocessing.text.text_to_word_sequence(text)
    sequence = [1]                                  # 1 = start token

    for word in words:
        index = word_index.get(word, 0) + 3
        if index >= vocab_size or word not in word_index:
            index = 2                               # 2 = unknown word
        sequence.append(index)

    padded = pad_sequences([sequence], maxlen=max_length, padding='post')
    prediction = model.predict(padded, verbose=0)[0][0]

    return 'Positive' if prediction >= 0.5 else 'Negative'


# ---------------------------------------------------------------------------
# 10. Try the models on new sentences
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PREDICTING NEW REVIEWS")
print("=" * 70)

sentences = [
    'This movie was amazing and I really enjoyed it',
    'This was a terrible movie and a waste of time',
    'The acting was excellent and the story was beautiful',
    'I hated this movie it was boring and disappointing'
]

for text in sentences:
    print('\nReview:', text)
    for name, model in models.items():
        print(' ', name, ':', predict_sentiment(text, model))

# Try your own review
print("\n" + "-" * 70)
text = "I really enjoyed this movie"
print('Review:', text)
for name, model in models.items():
    print(' ', name, ':', predict_sentiment(text, model))

# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------
best = results_df.loc[results_df["Test Accuracy (%)"].idxmax()]
simple = results_df.loc[results_df["Model"] == "SimpleRNN"].iloc[0]
gated = results_df[results_df["Model"] != "SimpleRNN"]

print("\n" + "=" * 70)
print("OBSERVATION")
print("=" * 70)
print(
    "\nBest model: {} at {:.2f}% test accuracy.\n\n"
    "SimpleRNN reached {:.2f}%, while the two gated cells averaged {:.2f}%.\n"
    "The reason is memory. A SimpleRNN carries everything in one hidden state\n"
    "that is rewritten at every word, so by the end of a 200-token review the\n"
    "opening sentences have largely faded. GRU and LSTM add gates that decide\n"
    "what to keep and what to drop, so an early 'this was terrible' is still\n"
    "there when the last word arrives.\n\n"
    "GRU and LSTM finish close together, which is the usual result on IMDB.\n"
    "GRU has fewer parameters and two gates instead of three, so it normally\n"
    "trains faster for the same accuracy - worth remembering when the dataset\n"
    "is larger than this one.".format(
        best["Model"], best["Test Accuracy (%)"],
        simple["Test Accuracy (%)"], gated["Test Accuracy (%)"].mean())
)

print("\nPlots saved in the Plots folder.")
print("Class Work completed successfully.")
