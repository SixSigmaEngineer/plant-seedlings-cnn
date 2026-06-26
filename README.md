# Plant Seedlings Classification — CNN

Automating crop-vs-weed identification from seedling photos cuts manual labour in agriculture. This project trains a **convolutional neural network (Keras / TensorFlow)** to classify seedling images into **12 plant species**.

---

## Dataset

`data/images.npy` — **4,750 images** at 128×128×3 — and `data/Labels.csv` with one species label per image.

> ⚠️ `images.npy` is ~220 MB and is **git-ignored**. Keep it locally in `data/` to run the notebook.

![Class distribution](images/class_distribution.png)

The 12 classes are moderately imbalanced. Sample seedling from each species:

![Sample grid](images/sample_grid.png)

Within a single class the images vary widely in scale, lighting and background:

![Intra-class variation](images/intraclass_samples.png)

---

## Architecture

![CNN architecture](images/architecture.png)

Three convolutional blocks (128 → 64 → 32 filters, each with max-pooling), batch normalisation, a dense head with dropout, and a 12-way softmax. Trained for 30 epochs with **image augmentation** (rotation + shifts) and a `ReduceLROnPlateau` schedule.

---

## Approach

1. Convert BGR → RGB, resize 128 → **64×64**, normalise to `[0, 1]`.
2. One-hot encode labels (`LabelBinarizer`).
3. Stratified **80 / 10 / 10** train / val / test split.
4. Train the CNN with on-the-fly augmentation.
5. Evaluate with accuracy, a per-class report, and a confusion matrix.

---

## Notes on results

Most species classify cleanly. The well-known hard pair is **Black-grass vs Loose Silky-bent**, which are visually near-identical at the seedling stage and account for most of the confusion. Transfer learning from a pretrained backbone is the natural next step to separate them. (Run the notebook to populate exact metrics — training is included end-to-end.)

---

## Run it

```bash
pip install -r requirements.txt
# place images.npy in data/
jupyter notebook notebooks/plant_seedlings_cnn.ipynb
```

**Stack:** Python · TensorFlow/Keras · OpenCV · scikit-learn · pandas · seaborn
