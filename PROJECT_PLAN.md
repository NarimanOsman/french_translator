# English → French Translator — Project Plan

**Tech:** Python, TensorFlow/Keras, RNN (LSTM), Seq2Seq (Encoder–Decoder), regex preprocessing, tokenization
**Platform:** Google Colab (free GPU)
**Dataset:** English–French sentence pairs from ManyThings.org Anki (`fra-eng.zip` → `fra.txt`)
<https://www.manythings.org/anki/>
**Repository:** <https://github.com/NarimanOsman/french_translator>

---

## Key Decisions
| Decision | Choice |
|---|---|
| Training environment | **Google Colab** with GPU runtime |
| Dataset size | **A subset of the data**, not the full ~230k pairs, so the data loads and the model trains faster |
| Subset size (starting point) | **~30,000 pairs**, short sentences only (≤ 10–12 words); can be raised to 50k later if time allows |
| Model approach | Plain LSTM Seq2Seq first, then add attention as version 2 |
| Code format | Colab notebook(s), saved in this GitHub repo |

---

## Phase 0 — Environment Setup (Google Colab)
1. Open a new Colab notebook → **Runtime → Change runtime type → GPU**.
2. Check the GPU: `tf.config.list_physical_devices('GPU')`.
3. TensorFlow, NumPy, Pandas and Matplotlib are already installed in Colab; install anything extra with `!pip install ...` (e.g., `nltk` for BLEU).
4. Mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) so the dataset, tokenizers and trained models are **not lost** when the Colab session ends.
5. Repository layout:
   ```
   french_translator/
   ├── notebooks/
   │   ├── 01_data_preprocessing.ipynb
   │   ├── 02_model_training.ipynb
   │   └── 03_translate_evaluate.ipynb
   ├── models/          # saved models + tokenizers (or kept on Drive if too large)
   ├── README.md
   └── PROJECT_PLAN.md
   ```
   Notebooks can be saved to GitHub straight from Colab: **File → Save a copy in GitHub**.

## Phase 1 — Get the Data and Choose the Subset
1. Download the dataset inside Colab:
   ```
   !wget https://www.manythings.org/anki/fra-eng.zip
   !unzip fra-eng.zip
   ```
   (If the site blocks the download, download the zip manually and upload it to Google Drive.)
2. Each line is: `English \t French \t attribution` → keep only the first two columns.
3. Explore: total number of pairs, sentence-length distribution, sample pairs.
4. **Select the subset:**
   - The file is roughly sorted from short to long sentences.
   - Keep only short sentence pairs (e.g., ≤ 10–12 words on each side).
   - Take **~30,000 pairs** (randomly sampled from the short pairs, using a fixed random seed so results can be reproduced).
   - Save the subset to Drive so the next sessions load it instantly.
5. Why a subset: smaller vocabulary, shorter sequences, faster loading, and training in minutes instead of hours on Colab's free GPU.

## Phase 2 — Preprocessing (Regex + Cleaning)
1. **Unicode normalization** (`unicodedata.normalize`), keeping French accents (é, è, à, ç…) because they carry meaning.
2. **Lowercase** all text.
3. **Regular expressions:**
   - Replace the French non-breaking spaces (` `, `\xa0`) with normal spaces.
   - Put spaces around punctuation: `re.sub(r"([?.!,¿])", r" \1 ", text)`
   - Remove unwanted characters: `re.sub(r"[^a-zA-ZÀ-ÿ?.!,']+", " ", text)`
   - Collapse multiple spaces: `re.sub(r"\s+", " ", text).strip()`
4. Optionally expand English contractions (`don't` → `do not`).
5. Add start/end tokens to the **French (target)** side: `<start> ... <end>`.
6. Remove duplicates, shuffle, and split into **train / validation / test** (80 / 10 / 10).

## Phase 3 — Tokenization, Encoding & Padding
1. Build **two separate tokenizers** (English and French) using `tf.keras.layers.TextVectorization` or `keras.preprocessing.text.Tokenizer`.
2. Include an `<unk>` token for unknown words; the subset keeps vocab small (roughly 5k–10k words per language).
3. **Encode**: sentences → integer sequences.
4. **Pad** to a fixed max length (`post` padding).
5. **Teacher forcing** inputs/targets:
   - decoder input  = `<start> je suis étudiant`
   - decoder target = `je suis étudiant <end>`
6. Wrap in a `tf.data.Dataset` (batch, shuffle, prefetch).
7. Save the tokenizers to Drive (they are needed for translation later).

## Phase 4 — Model Architecture (Seq2Seq with LSTM)
**Version 1 — Baseline:**
- **Encoder:** `Embedding` → `LSTM(return_state=True)` → hidden state `h` and cell state `c` (the "context vector").
- **Decoder:** `Embedding` → `LSTM(return_sequences=True)` initialized with the encoder states → `Dense(vocab_fr, softmax)`.
- Loss: `sparse_categorical_crossentropy` with **masking** so padding is ignored.
- Optimizer: Adam.

**Version 2 — Improved:**
- **Attention mechanism** (Bahdanau / Luong).
- Optionally: Bidirectional LSTM encoder, dropout.

## Phase 5 — Training
1. Starting hyperparameters: embedding dim 256, LSTM units 512, batch size 64, 20–30 epochs.
2. Callbacks: `ModelCheckpoint` (saving to Drive), `EarlyStopping` on validation loss.
3. Plot training vs validation loss/accuracy to spot overfitting.
4. Save the final model to Drive.

## Phase 6 — Inference (Decoding / Translation)
1. Build an **inference encoder** (sentence → states).
2. Build an **inference decoder** (one token + states → next token + new states).
3. **Greedy decoding:** start with `<start>`, pick the most likely word, feed it back, stop at `<end>` or the max length.
4. Optional: **beam search**.
5. `translate("How are you?")` → `"comment allez vous ?"`, applying the *same* preprocessing as in training.

## Phase 7 — Evaluation
1. **BLEU score** on the test set (`nltk.translate.bleu_score`).
2. Manual review of sample translations, both good and bad.
3. Compare Version 1 (plain LSTM) and Version 2 (attention).
4. Optional: attention heatmap.

## Phase 8 — Interface (Optional)
- A translation cell in Colab, or a small Gradio app (runs directly inside Colab with a shareable link).

## Phase 9 — Documentation
- `README.md`: project description, how to run it on Colab, results (loss curves, BLEU, example translations), limitations.

---

## Open Questions
1. Is this for a course/assignment with required deliverables (report, presentation, specific metrics)?
2. Is a Gradio interface wanted, or is translating inside the notebook enough?
3. Confirm the subset size: start at ~30k short pairs?
