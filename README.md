# PlantVillage Tomato Disease Classification

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahamadou-M-Traore/PlantVillage-Tomato-Disease-Classification/blob/main/PlantVillage_Tomato_Disease_Classification.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-orange)

**Student project** for the Deep Learning course at **Istanbul Arel University**.

We use leaf photos to find **tomato diseases**. The model looks at one leaf and predicts one of **10 classes**.

---

## Table of contents

1. [Project goal](#project-goal)
2. [Dataset](#dataset)
3. [What is inside the notebook](#what-is-inside-the-notebook)
4. [Results](#results)
5. [How to run](#how-to-run)
6. [Project files](#project-files)
7. [Useful links](#useful-links)
8. [Author](#author)

---

## Project goal

We want to:

- Download and look at the **PlantVillage** images.
- Train a **CNN** (Convolutional Neural Network) from scratch.
- Use the CNN as a **feature extractor**.
- Compare **classical machine learning** and **ensemble** models.
- Try **K-Means** clustering (unsupervised learning).
- Explain one prediction with **Grad-CAM** (XAI).

> [!WARNING]
> **Note:** The **test set** is kept separate. We use it only for the final evaluation.

---

## Dataset

| Item | Value |
|---|---|
| **Name** | PlantVillage |
| **Source** | [Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage) |
| **Plant used** | Tomato only |
| **Classes** | 10 |
| **Images** | 18,160 |
| **Image folder** | `PlantVillage/raw/segmented` |

### The 10 classes

1. Bacterial spot
2. Early blight
3. Late blight
4. Leaf mold
5. Septoria leaf spot
6. Spider mites (two-spotted spider mite)
7. Target spot
8. Tomato yellow leaf curl virus
9. Tomato mosaic virus
10. Healthy

### Data split

| Set | Images | Share |
|---|---|---|
| **Training** | 12,712 | 70% |
| **Validation** | 2,724 | 15% |
| **Test** | 2,724 | 15% |

We use a **stratified split**. Each set keeps the same class proportions.

> [!WARNING]
> **Note:** The classes are **not balanced**. The yellow leaf curl virus class has 5,357 images. The mosaic virus class has only 373 images. This is why we also look at **macro-F1**.

---

## What is inside the notebook

| Step | Topic |
|---|---|
| 1 | Install and import libraries |
| 2 | Find the 10 tomato classes |
| 3 | Build the image list and inspect the data |
| 4 | Train, validation and test split |
| 5 | Preprocessing (resize to 160 x 160, normalize, augmentation) |
| 6 | Build the **CNN** |
| 7 | Train the CNN and watch **overfitting** |
| 8 | Evaluate the CNN on the test set |
| 9 | Extract **128 CNN features** (embeddings) |
| 10 | **Supervised models**: Logistic Regression, Linear SVM, Random Forest |
| 11 | **Boosting** (AdaBoost) and **Stacking** |
| 12 | **K-Means** clustering with PCA |
| 13 | **Decision boundaries** (2D illustration) |
| 14 | Final comparison on the test set |
| 15 | **Grad-CAM** (Explainable AI) |
| 16 | Test a new leaf image |
| 17 | Save the model and the results |
| 18 | Conclusion |

### CNN settings

| Setting | Value |
|---|---|
| Image size | 160 x 160 |
| Batch size | 32 |
| Optimizer | Adam (learning rate 0.001, weight decay 1e-4) |
| Loss | Cross-Entropy |
| Epochs | 8 |
| Dropout | 0.3 |
| Model selection | Best **validation loss** |
| Pre-trained model | **No**. The CNN is trained from scratch. |

---

## Results

### Final comparison on the test set

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| **Logistic Regression** (on CNN features) | **0.9604** | **0.9495** |
| **Stacking** | 0.9578 | 0.9463 |
| **AdaBoost** (Boosting) | 0.9064 | 0.8775 |
| **CNN** | 0.8539 | 0.8094 |

### Validation results

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Logistic Regression | 0.9537 | 0.9395 |
| Random Forest (Bagging) | 0.9501 | 0.9352 |
| Linear SVM | 0.9486 | 0.9330 |
| Stacking | 0.9515 | 0.9379 |
| AdaBoost (Boosting) | 0.8858 | 0.8539 |

### K-Means clustering

| Score | Value |
|---|---|
| **Adjusted Rand Index (ARI)** | 0.4698 |
| **Normalized Mutual Information (NMI)** | 0.5932 |

The labels are **not** given to K-Means. We use them only to check the clusters.

### Grad-CAM example

- True class: **Target spot**
- Predicted class: **Target spot**
- Confidence: **0.5563**

> [!WARNING]
> **Note:** Grad-CAM shows where the model looked. It does **not** prove that the model understands the disease like a plant expert.

### Main findings

- The **CNN** reaches **85.39%** test accuracy.
- Classical models on **CNN features** do better than the CNN alone.
- **Early blight** has the lowest recall for the CNN (0.41).
- The **yellow leaf curl virus** class has the best F1-score (0.96).
- The validation loss moves up and down during training. The best epoch is chosen by **validation loss**.

---

## How to run

### Option 1: Google Colab (easiest)

> [!NOTE]
> **Action:**
> 1. Click the **Open in Colab** button at the top of this page.
> 2. Go to **Runtime**, then **Change runtime type**.
> 3. Choose **T4 GPU**.
> 4. Click **Runtime**, then **Run all**.

The first code cell downloads the dataset (about **2 GB**) from Hugging Face. This takes a short time on Colab.

### Option 2: Your own computer

> [!NOTE]
> **Action:**
> 1. Download the notebook from this repository.
> 2. Open it in **Jupyter** or **VS Code**.
> 3. Run the cells in order.

You need **Python 3** and these libraries:

```text
datasets
huggingface_hub
torch
torchvision
scikit-learn
matplotlib
seaborn
pandas
tqdm
pillow
```

> [!WARNING]
> **Note:** A **GPU** is not required, but training is much faster with one.

### Test your own leaf image

In step 16, change the value of `NEW_IMAGE_PATH` to the path of your image. Then run the cell.

---

## Project files

| File | Description |
|---|---|
| `PlantVillage_Tomato_Disease_Classification.ipynb` | Main notebook with all the code |
| `README.md` | This file |
| `tomato_disease_cnn.pth` | Saved CNN model (created by the notebook) |
| `model_comparison_results.csv` | Final comparison table (created by the notebook) |

---

## Useful links

1. **Dataset (Hugging Face):** [https://huggingface.co/datasets/mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
2. **Google Scholar (Mohanty et al., 2016 paper):** [Search the paper](https://scholar.google.com/scholar?q=%22Using+Deep+Learning+for+Image-Based+Plant+Disease+Detection%22)
3. **Original scientific paper (Frontiers):** [https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full)
4. **GitHub project:** [https://github.com/Mahamadou-M-Traore/PlantVillage-Tomato-Disease-Classification](https://github.com/Mahamadou-M-Traore/PlantVillage-Tomato-Disease-Classification)

---

## Author

**Mahamadou Massaman Traore**
Computer Engineering student, Istanbul Arel University

GitHub: [Mahamadou-M-Traore](https://github.com/Mahamadou-M-Traore)

---

## Credits

The PlantVillage dataset comes from the work of **Mohanty, Hughes and Salathé (2016)**. Please read the original paper for more details.
