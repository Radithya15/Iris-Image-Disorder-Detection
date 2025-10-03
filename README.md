# Iris-Image-Disorder-Detection
# Iris Disease Detection using Deep Learning

## Introduction

This project aims to develop a deep learning model for the binary classification of iris images to detect the presence of disease. Iris diseases can be a significant threat to crop yield, and early detection is crucial for effective management. Leveraging the power of convolutional neural networks (CNNs) and transfer learning, this project builds a model that can distinguish between healthy and diseased iris plants based on images.

The dataset used in this project is sourced from Kaggle, titled "Iris Disease Detection Dataset". It comprises a collection of images categorized into 'Healthy' and various 'Diseased' classes. For this binary classification task, all images belonging to specific disease categories have been consolidated into a single 'Diseased' class.

## Approach

This project adopted the following approach to build the iris disease detection model:

1.  **Data Preparation:** The original dataset, which contained multiple disease classes, was restructured for binary classification. Images from all specific disease categories (Central Serous Chorioretinopathy, Diabetic Retinopathy, Disc Edema, Glaucoma, Macular Scar, Myopia, Pterygium, Retinal Detachment, Retinitis Pigmentosa) were combined into a single 'Diseased' class. The 'Healthy' class remained separate. The dataset was split into training and validation sets.
2.  **Data Augmentation:** To increase the diversity of the training data and improve the model's generalization, various data augmentation techniques were applied. These included rescaling, rotation, width and height shifts, shear transformations, zooming, and horizontal flipping.
3.  **Transfer Learning with MobileNetV2:** A pre-trained MobileNetV2 model, trained on the vast ImageNet dataset, was used as the base for our model. This technique leverages the powerful feature extraction capabilities learned by the model on a large dataset. The pre-trained weights of the MobileNetV2 layers were frozen to retain their learned features.
4.  **Model Training:** A custom classification head, consisting of a Global Average Pooling layer and a Dense layer with a sigmoid activation for binary output, was added on top of the frozen MobileNetV2 base. The model was compiled using the Adam optimizer and binary cross-entropy loss. It was then trained for 3 epochs using the augmented training data.
5.  **Model Evaluation:** The model's performance was evaluated using the validation set (which served as a test set for simplicity). A confusion matrix was generated to visualize the model's predictions and identify misclassifications. Additionally, plots of the training and validation accuracy and loss over the training epochs were generated to assess the model's learning progress and identify potential overfitting.

## Setup and Usage

To run this notebook and reproduce the results, follow these steps:

1.  **Obtain a Kaggle API Key:**
    *   Go to your Kaggle account settings (`https://www.kaggle.com/<your_username>/account`).
    *   Under the "API" section, click "Create New API Token". This will download a `kaggle.json` file to your computer.

2.  **Place the Kaggle API Key:**
    *   Create a directory named `.kaggle` in your home directory if it doesn't already exist (`mkdir -p ~/.kaggle`).
    *   Move the downloaded `kaggle.json` file into this directory (`mv kaggle.json ~/.kaggle/`).
    *   Set the appropriate file permissions (`chmod 600 ~/.kaggle/kaggle.json`) to secure your token.

3.  **Install Dependencies:**
    The necessary Python libraries are installed within the notebook using `pip`. The key libraries include:
    *   `tensorflow`
    *   `numpy`
    *   `matplotlib`
    *   `seaborn`
    *   `opencv-python`
    *   `sklearn`
    *   `kaggle`
    These will be automatically installed when you run the first code cell that requires them.


## Results

### Model Evaluation

The trained model was evaluated on the validation set to assess its performance in classifying iris images as 'Diseased' or 'Healthy'.

*   **Confusion Matrix:** The confusion matrix provides a detailed breakdown of the model's predictions versus the true labels. The matrix shows the number of true positives, true negatives, false positives, and false negatives. (Refer to the Confusion Matrix plot generated during execution). This helps in understanding where the model is performing well and where it is making errors (e.g., misclassifying Diseased as Healthy or vice versa).

![Confusion Matrix](confusion%20matrix.png)

*   **Accuracy and Loss Plots:** Plots of the training and validation accuracy and loss over the epochs illustrate the model's learning process. (Refer to the Training and Validation Accuracy and Loss plots). These plots show how well the model is fitting the training data and how well it generalizes to unseen validation data. Observing the trends in these plots helps in identifying potential issues like overfitting (where training performance improves but validation performance degrades).

![Training and Validation](training%20and%20validation%20plot.png)

### Explainability (Grad-CAM)

To gain insight into which parts of the image the model focuses on when making a prediction, Grad-CAM (Gradient-weighted Class Activation Mapping) was used. This technique generates a heatmap that highlights the regions in the input image that were most important for the model's classification decision.

*   **Grad-CAM Visualizations:** The generated Grad-CAM overlays show the heatmap superimposed on sample images. (Refer to the Grad-CAM Overlay images). Hotter colors (e.g., red/yellow) indicate areas of higher importance for the model's prediction, while cooler colors (e.g., blue) indicate areas of lower importance. These visualizations help in verifying if the model is focusing on relevant visual features (like signs of disease in the iris) or if it is being influenced by irrelevant background information. Examples for both 'Diseased' and 'Healthy' classes are shown to understand the model's focus in different scenarios.

![Grad-CAM Example 1](Grad-CAM%20Example%201.png)  
![Grad-CAM Example 2](Grad-CAM%20Example%202.png)  

