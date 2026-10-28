# Smart Waste Classification Using Deep Learning and Transfer Learning
## Academic Project Report

**Department of Computer Science and Engineering**  
**B.Tech Programme — Computer Vision Mini Project**

---

## Title Page

| | |
|---|---|
| **Project Title** | Smart Waste Classification Using Deep Learning and Transfer Learning |
| **Subject** | Computer Vision |
| **Programme** | B.Tech Computer Science and Engineering |
| **Guide** | [Name of Faculty Guide] |
| **Team Members** | [Student Name(s) and Roll Number(s)] |
| **Academic Year** | [Year] |
| **Submission Date** | [Date] |

---

## Abstract

Improper waste disposal is a growing environmental concern. Manual sorting of waste is time-consuming, error-prone, and difficult to scale. This project presents an AI-powered waste classification system that uses **MobileNetV2 transfer learning** to classify images of waste into six categories: Cardboard, Glass, Metal, Paper, Plastic, and Trash.

The system is trained on the Kaggle Garbage Classification dataset and deployed as an interactive **Streamlit web application** that accepts image uploads, runs real-time inference, and provides recycling guidance. A two-phase training strategy—first training the classification head and then optionally fine-tuning upper base layers—is employed to maximise accuracy on a relatively small dataset while remaining practical for CPU training.

The project demonstrates end-to-end deep learning model development including data pipeline construction, transfer learning, regularisation, evaluation with precision/recall/F1/confusion matrix metrics, and deployment in a polished user interface.

---

## 1. Introduction

Global waste generation exceeds **2 billion tonnes per year**, with recycling rates remaining below 20% in many regions (World Bank, 2018). Incorrect sorting at the point of disposal is a major barrier to effective recycling. Automated visual inspection, powered by computer vision and deep learning, offers a scalable and cost-effective solution to assist individuals and recycling facilities in correctly sorting waste.

Convolutional Neural Networks (CNNs) have demonstrated human-level performance on image classification benchmarks. **Transfer learning** allows state-of-the-art image representations learned from large datasets (such as ImageNet) to be adapted for domain-specific tasks with relatively small training data, significantly reducing training time and hardware requirements.

This project applies these techniques to build a practical, deployable waste classification system accessible through a web browser.

---

## 2. Problem Statement

Design and implement an AI system that:
1. Accepts an image of a waste item as input.
2. Classifies the waste into one of six categories.
3. Provides a confidence score and top alternative predictions.
4. Offers actionable recycling guidance for the predicted category.
5. Runs on standard consumer hardware (CPU) without requiring cloud services.

---

## 3. Objectives

1. Collect and validate the Kaggle Garbage Classification dataset.
2. Implement a robust data pipeline with preprocessing and augmentation.
3. Build a MobileNetV2 transfer learning model with a custom classification head.
4. Train the model using a two-phase strategy (head → fine-tuning).
5. Evaluate the model with standard classification metrics on a held-out test set.
6. Deploy the trained model in a Streamlit web application.
7. Provide recycling guidance based on the predicted waste category.
8. Document the project thoroughly for academic submission.

---

## 4. Literature Background

### 4.1 Convolutional Neural Networks
LeCun et al. (1989) introduced CNNs for image recognition. Deep CNNs such as AlexNet (Krizhevsky, 2012), VGG (Simonyan, 2014), ResNet (He, 2016), and MobileNet (Howard, 2017) progressively improved accuracy and efficiency.

### 4.2 Transfer Learning
Pan & Yang (2010) formalised transfer learning. For computer vision, Yosinski et al. (2014) demonstrated that features learned on ImageNet transfer effectively to diverse target tasks, especially in low-data regimes.

### 4.3 MobileNetV2
Sandler et al. (2018) introduced MobileNetV2 with inverted residuals and linear bottlenecks, achieving excellent accuracy-to-computation trade-offs suitable for mobile and embedded deployment. MobileNetV2 is an ideal backbone for this project due to:
- Low computational cost (ideal for CPU inference)
- Strong ImageNet pretrained weights available via Keras
- Proven effectiveness in fine-grained classification tasks

### 4.4 Waste Classification Prior Work
- Awe et al. (2017): CNN-based waste classification achieving ~87% on limited categories.
- Yang et al. (2016): Support vector machines on hand-crafted features, ~62% on 6 categories.
- Mittal et al. (2018): Deep learning achieving >90% on 2-class segregation.

---

## 5. Dataset Description

**Source:** Kaggle Garbage Classification Dataset  
**URL:** https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification  
**License:** Creative Commons (verify on Kaggle before redistribution)

### 5.1 Dataset Statistics

| Class | Approx. Count |
|-------|---------------|
| Cardboard | ~403 |
| Glass | ~501 |
| Metal | ~410 |
| Paper | ~594 |
| Plastic | ~482 |
| Trash | ~137 |
| **Total** | **~2,527** |

> **Note:** Actual counts depend on the downloaded version. Run `python scripts/inspect_dataset.py` for exact numbers.

### 5.2 Data Characteristics
- Images: RGB, various sizes and aspect ratios
- Formats: JPG/JPEG (primarily)
- Collection: Web scraping and real-world photography
- Variability: Different lighting conditions, angles, backgrounds, and image quality

### 5.3 Dataset Challenges
- **Class imbalance:** Trash class significantly underrepresented (~137 images vs. 594 for Paper)
- **Background clutter:** Many images contain complex backgrounds
- **Size variation:** Images range from ~100×100 to >1000×1000 pixels
- **Ambiguity:** Some items could plausibly belong to multiple categories (e.g., a plastic-coated paper cup)

---

## 6. System Architecture

```
┌─────────────────────────────────────────────────────┐
│                  User Interface                      │
│              (Streamlit Web App)                     │
└────────────────────┬────────────────────────────────┘
                     │ Image Upload
                     ▼
┌─────────────────────────────────────────────────────┐
│              Preprocessing Pipeline                  │
│  Decode → Resize (224×224) → MobileNetV2 Normalise  │
└────────────────────┬────────────────────────────────┘
                     │ Preprocessed Tensor (1, 224, 224, 3)
                     ▼
┌─────────────────────────────────────────────────────┐
│           MobileNetV2 Transfer Learning Model        │
│  Base (frozen/fine-tuned) → GAP → Dense → Softmax   │
└────────────────────┬────────────────────────────────┘
                     │ Probability vector (6,)
                     ▼
┌─────────────────────────────────────────────────────┐
│              Prediction & Guidance                   │
│  Top-K classes, confidence, recycling guidance JSON  │
└─────────────────────────────────────────────────────┘
```

---

## 7. Mathematical Foundation

### 7.1 Softmax Output

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}, \quad K = 6$$

where $z_i$ is the raw logit for class $i$. The output gives a probability distribution summing to 1.

### 7.2 Categorical Cross-Entropy Loss

$$\mathcal{L} = -\sum_{i=1}^{K} y_i \log(\hat{p}_i)$$

where $y_i$ is the one-hot ground truth and $\hat{p}_i$ is the predicted probability for class $i$.

### 7.3 Depthwise Separable Convolution (MobileNetV2 core)

Standard convolution: $O(D_K^2 \cdot M \cdot N \cdot D_F^2)$  
Depthwise separable: $O(D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2)$

Reduction factor: $\dfrac{1}{N} + \dfrac{1}{D_K^2}$ ≈ **8–9× fewer FLOPs** for 3×3 filters.

### 7.4 Adam Optimiser Update Rule

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Defaults: $\alpha=0.001$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-7}$.

### 7.5 Evaluation Metrics

$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \quad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

$$\text{Macro F1} = \frac{1}{K}\sum_{c=1}^{K} F_{1,c}, \quad \text{Weighted F1} = \sum_{c=1}^{K} w_c \cdot F_{1,c}$$

---

## 8. CNN and Transfer Learning Methodology

### 8.1 Transfer Learning Strategy

Transfer learning leverages weights pretrained on **ImageNet** (14M images, 1000 classes). The MobileNetV2 backbone has already learned hierarchical representations—edges, textures, shapes, and object parts—that are highly transferable to waste image classification.

**Phase 1 — Classification Head Training:**
- Freeze all MobileNetV2 base layers
- Train only the new classification head (GlobalAveragePooling → Dense → Dropout → Softmax)
- Learning rate: 0.001 (Adam)
- Advantage: Fast convergence; prevents early destruction of pretrained features

**Phase 2 — Fine-Tuning:**
- Unfreeze upper MobileNetV2 layers (from layer 100 onward, ~55 layers)
- Train end-to-end with much lower learning rate: 0.0001
- Advantage: Allows upper layers to adapt to the waste image domain

### 8.2 Regularisation

- **Dropout (0.3):** Randomly zeroes 30% of head layer activations during training to prevent co-adaptation
- **BatchNormalisation:** Normalises layer inputs, reduces internal covariate shift, allows higher learning rates
- **EarlyStopping:** Halts training when `val_accuracy` stops improving (patience=7 epochs)
- **ReduceLROnPlateau:** Halves learning rate when `val_loss` plateaus (patience=3 epochs)

### 8.3 Data Augmentation

Applied to the training set only (never to val/test):
- Random horizontal flip
- Random brightness/contrast/saturation perturbation
- Random crop via zoom

---

## 9. Implementation

### 9.1 Data Pipeline

1. **Discovery:** Walk `data/garbage/` to find class directories (handles nested layouts)
2. **Validation:** Open each image with Pillow to detect corrupt files
3. **Splitting:** Stratified split → 70% train, 15% val, 15% test (no overlap, reproducible seed)
4. **tf.data pipeline:** Parallel map, prefetch, shuffle (training only)
5. **Preprocessing:** MobileNetV2's `preprocess_input` scales pixels to [-1, 1]

### 9.2 Model Configuration (config/config.yaml)

Key parameters:
- `image_size`: [224, 224]
- `dropout_rate`: 0.3
- `batch_size`: 32
- `epochs` (Phase 1): 25
- `fine_tuning.epochs` (Phase 2): 15
- `fine_tuning.unfreeze_from_layer`: 100

### 9.3 Training Callbacks

| Callback | Monitor | Trigger |
|----------|---------|---------|
| EarlyStopping | val_accuracy | Stop if no improvement for 7 epochs |
| ModelCheckpoint | val_accuracy | Save best model only |
| ReduceLROnPlateau | val_loss | Halve LR after 3 plateau epochs |
| TensorBoard | — | Log to outputs/tensorboard_logs/ |

---

## 10. Experimental Setup

| Parameter | Value |
|-----------|-------|
| Python version | 3.11 |
| TensorFlow version | 2.15.0 |
| Hardware | CPU (Intel/AMD) |
| Training Phase 1 epochs | Up to 25 (early stopping) |
| Training Phase 2 epochs | Up to 15 (early stopping) |
| Batch size | 32 |
| Train split | 70% |
| Validation split | 15% |
| Test split | 15% |
| Random seed | 42 |

---

## 11. Results and Discussion

> **⚠️ Note:** The results below are **placeholders**. Replace with actual values after training and evaluation. See `docs/RESULTS_TEMPLATE.md`.

### 11.1 Training Results

| Metric | Phase 1 | Phase 2 |
|--------|---------|---------|
| Best Validation Accuracy | [FILL AFTER TRAINING] | [FILL AFTER TRAINING] |
| Epochs Run | [FILL] | [FILL] |
| Final Training Loss | [FILL] | [FILL] |

### 11.2 Test Set Evaluation

| Metric | Value |
|--------|-------|
| Test Accuracy | [FILL AFTER EVALUATION] |
| Macro F1-Score | [FILL] |
| Weighted F1-Score | [FILL] |
| Macro Precision | [FILL] |
| Macro Recall | [FILL] |

### 11.3 Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| cardboard | [FILL] | [FILL] | [FILL] | [FILL] |
| glass | [FILL] | [FILL] | [FILL] | [FILL] |
| metal | [FILL] | [FILL] | [FILL] | [FILL] |
| paper | [FILL] | [FILL] | [FILL] | [FILL] |
| plastic | [FILL] | [FILL] | [FILL] | [FILL] |
| trash | [FILL] | [FILL] | [FILL] | [FILL] |

### 11.4 Discussion

- The trash class is expected to perform worst due to its small size (~137 images).
- Cardboard and paper may be confused due to visual similarity.
- Fine-tuning is expected to improve accuracy by 3–8 percentage points over head-only training.

---

## 12. Limitations

1. **Small dataset:** ~2,527 images total. Real-world performance may degrade on novel waste types.
2. **Class imbalance:** Trash class has ~4.5× fewer samples than Paper; model may underperform on Trash.
3. **Domain gap:** Model trained on Kaggle images may perform worse on images taken in different lighting, angles, or backgrounds.
4. **Contamination blindness:** The model cannot determine whether a recyclable item is contaminated.
5. **Local rule variation:** Recycling rules differ by municipality; guidance in this app is general-purpose only.
6. **CPU speed:** Inference takes 1–3 seconds per image on CPU; training takes hours.
7. **Single-item assumption:** The model expects one dominant waste item per image; multi-item scenes may produce lower accuracy.

---

## 13. Ethical Considerations

- **Data usage:** The Kaggle dataset is used for educational purposes. Redistribution should be verified against the dataset's license.
- **Bias:** The dataset may not represent all waste types across global contexts; performance in different geographic regions may vary.
- **Overreliance:** This tool should assist, not replace, professional waste management advice.
- **Hazardous materials:** Do not rely on this system for hazardous waste disposal decisions.
- **Privacy:** The application does not store uploaded images or user data.

---

## 14. Future Scope

1. **Larger dataset:** Augment with additional web-scraped images or datasets (e.g., TACO, TrashNet).
2. **Real-time video:** Process video streams from recycling conveyor belts.
3. **Mobile deployment:** Export to TensorFlow Lite for Android/iOS.
4. **Additional categories:** Extend to e-waste, hazardous materials, organic waste.
5. **Contamination detection:** Classify contaminated recyclables vs. clean ones.
6. **Multi-language recycling guidance:** Localise guidance for different municipalities.
7. **Edge deployment:** Deploy on Raspberry Pi or NVIDIA Jetson for embedded sorting systems.

---

## 15. Conclusion

This project successfully demonstrates the application of transfer learning and computer vision to the practical problem of automated waste classification. Using MobileNetV2 pretrained on ImageNet, a two-phase training strategy, and a comprehensive evaluation pipeline, the system provides a complete end-to-end solution from raw dataset to deployed web application.

The Streamlit application makes the model accessible to non-technical users through an intuitive interface that provides not only classification results but actionable recycling guidance. The modular codebase, centralised configuration, and full test suite make the project suitable for further research and development.

---

## References

1. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *NeurIPS*, 25.
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*.
3. Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE TKDE*, 22(10), 1345–1359.
4. Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *NeurIPS*, 27.
5. Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition. *arXiv:1409.1556*.
6. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
7. Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *ICLR 2015*.
8. Awe, O., Mengistu, R., & Sreedhar, V. (2017). Smart trash net: Waste localization and classification. *CS229 Stanford*.
9. Yang, M., & Thung, G. (2016). Classification of trash for recyclability status. *CS229 Stanford*.
10. Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning.
11. World Bank (2018). *What a Waste 2.0: A Global Snapshot of Solid Waste Management to 2050*.
