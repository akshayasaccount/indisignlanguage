# Sign Language Recognition from Hand Images

A 24-class image classifier that predicts a fingerspelled letter from one photo of a hand. It compares classical machine learning with deep learning, then tests whether the high scores can be trusted.

**Notebook:** [`PRAICP-1000-IndiSignLang.ipynb`](PRAICP-1000-IndiSignLang.ipynb)

## Key finding

Every model scored above **99.7%** on the test set. Even Logistic Regression scored 99.87%, so I tested the data itself:

- A model that saw only **two small background corners** of each image still predicted the letter **92.6%** of the time, against 5.2% for always guessing the largest class. The background was leaking the answer.
- Neighbouring images in each folder are near-identical frames, so a random split puts near-copies in both train and test. On a harder split (first 80% of each folder to train, last 20% to test), **HOG features fell from 99.90% to 80.54%**, while **pretrained MobileNetV2 features held at 97.58%**.

The headline score describes this dataset, not new signers in new places.

## Dataset

| Item | Value |
|---|---|
| Images | 4,972 (4,971 after removing one exact duplicate) |
| Classes | 24 letters: A–Y without J and Z, which need motion |
| Images per class | 116 (H) to 259 (B) |
| Resolutions | 640×480, 1920×1088 and 1088×1920, with exactly one resolution per class |

The notebook downloads the dataset automatically. It is not stored in this repository.

## Approach

1. **Preprocessing:** BGR to RGB, centre crop to a square, resize to 96×96
2. **Split:** stratified 70% train / 15% validation / 15% test
3. **Imbalance:** class weights, plus macro-averaged metrics
4. **Augmentation** (neural networks only): flips, rotation, shifts, zoom, brightness and contrast
5. **Models:**
   - **HOG + classical ML:** 1,764 HOG features with Logistic Regression, SVM (RBF) and Random Forest
   - **CNN from scratch:** 4 convolution blocks (32 to 256 filters), global average pooling, dropout, softmax; 396,024 parameters
   - **MobileNetV2 transfer learning:** ImageNet weights; head trained first, then the top 30 layers fine-tuned at a 10× lower learning rate
6. **Model selection:** on validation data only; the test set is used once for the final score

## Results

| Model | Validation accuracy | Test accuracy | Test macro F1 | Training time |
|---|---|---|---|---|
| HOG + Logistic Regression | 100.00% | 99.87% | 0.9983 | 0.3 s |
| HOG + SVM (RBF) | 100.00% | 99.87% | 0.9981 | 13.5 s |
| HOG + Random Forest | 99.60% | 99.87% | 0.9981 | 10.3 s |
| CNN (from scratch) | 99.46% | 99.73% | 0.9977 | 885.3 s |
| MobileNetV2 (transfer learning) | 99.46% | 99.73% | 0.9976 | 328.0 s |

Training times are from a 2-core CPU. Metrics: accuracy, macro precision, macro recall, macro F1 and a confusion matrix.

### Reliability checks

| Check | Result |
|---|---|
| Background-only model (two top corners) | 92.6% accuracy |
| HOG + Logistic Regression: random split → harder split | 99.90% → 80.54% |
| Pretrained MobileNetV2 features + Logistic Regression: random split → harder split | 100.00% → 97.58% |

## Saved model

The CNN is saved as `isl_outputs/isl_sign_model.keras` (4.8 MB) with `class_names.json`. The function `predict_sign()` returns the top 3 letters with probabilities, taking about 54 ms per image on CPU.

## Limitations

- Classifies static hand shapes only. There is no motion and no hand detection, so the background is part of the input.
- The test score comes from a random split of near-identical frames, so accuracy on new people is unmeasured.
- The dataset is labelled Indian Sign Language, but the signs are one-handed and look closer to American fingerspelling. ISL fingerspelling is usually two-handed, so the labels should be checked with a signer before real use.
- The fine-tuned CNN and MobileNetV2 were not run on the harder split.

## Next steps

1. Run the harder split on the CNN and fine-tuned MobileNetV2, and deploy whichever holds up better
2. Crop the hand first (for example with MediaPipe Hands) so the background cannot influence the prediction
3. Collect images from more signers, backgrounds and cameras, and split by person
4. Convert the model to TensorFlow Lite for phone or webcam use
5. Add video models for motion-based signs such as J and Z

## How to run

```
pip install -r requirements.txt
```

```
jupyter notebook PRAICP-1000-IndiSignLang.ipynb
```

Run all cells from top to bottom. A full run takes about 20–25 minutes on a 2-core CPU. Set `QUICK_RUN = True` in the settings cell for a short test run.
