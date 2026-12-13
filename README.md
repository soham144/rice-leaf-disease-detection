# Rice Leaf Disease Detection

Classifying rice leaf images into three diseases with CNNs and transfer learning: Bacterial leaf blight, Brown spot and Leaf smut.

## Dataset

119 images: 40 Bacterial leaf blight, 40 Brown spot and 39 Leaf smut. This is the [Rice Leaf Diseases dataset](https://archive.ics.uci.edu/dataset/486/rice+leaf+diseases) from the UCI Machine Learning Repository. The images are not included in this repo.

## Approach

1. **EDA:** class balance, image sizes and aspect ratios, brightness, RGB colour distribution, and sample images from each class.
2. **Preprocessing:** RGB conversion, resizing to 224 × 224, normalisation, and a stratified train / validation / test split (83 / 18 / 18 images).
3. **Data augmentation:** random rotation, flip, zoom, translation and contrast, to deal with the very small dataset.
4. **Models:**
   - A custom CNN, without and with augmentation.
   - Three transfer learning models with frozen ImageNet weights: MobileNetV2, VGG16 and ResNet50.
   - Early stopping and learning-rate reduction during training.
5. **Evaluation:** accuracy, macro precision, recall and F1, confusion matrices, and training curves.

## Results (test set, 18 images)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| ResNet50 | 0.833 | 0.889 | 0.833 | 0.822 |
| MobileNetV2 | 0.667 | 0.750 | 0.667 | 0.643 |
| CNN with augmentation | 0.611 | 0.631 | 0.611 | 0.610 |
| VGG16 | 0.611 | 0.611 | 0.611 | 0.585 |
| Custom CNN | 0.444 | 0.312 | 0.444 | 0.362 |

- Transfer learning clearly beats training a CNN from scratch on so few images.
- MobileNetV2 had the best validation accuracy (0.889), and ResNet50 scored best on the test set.
- With only 18 test images, these numbers vary a lot. More images are needed before the model can be used in the field.

## Run it

The notebook was built in Google Colab and uses Google Drive for the dataset and results. Mount your Drive, or change `PROJECT_PATH` / `DATASET_PATH` to local folders.

```bash
pip install -r requirements.txt
jupyter notebook rice_leaf_disease_detection.ipynb
```
