# Viva Questions & Answers
## Smart Waste Classification — Computer Vision Mini Project

*25 questions covering CNNs, transfer learning, MobileNetV2, preprocessing, evaluation metrics, and deployment.*

---

### Q1. What is a Convolutional Neural Network (CNN)?
**A.** A CNN is a deep learning architecture designed for grid-structured data such as images. It uses *convolutional layers* that apply learnable filters to detect spatial features (edges, textures, shapes), followed by *pooling layers* to reduce spatial dimensions and *fully connected layers* for classification. The key advantage over standard MLPs is **parameter sharing** (the same filter is applied across the image), which dramatically reduces parameters and introduces **translation invariance**.

---

### Q2. What is transfer learning and why is it used in this project?
**A.** Transfer learning is the practice of reusing a model trained on a large dataset (the *source domain*) for a different but related task (the *target domain*). In this project, MobileNetV2's weights pretrained on **ImageNet** (1.4M images, 1000 classes) are used as a feature extractor for waste classification. This provides three major benefits:
1. Better accuracy with less training data (~2,527 waste images vs. millions needed from scratch)
2. Drastically reduced training time
3. Avoids overfitting to small datasets

---

### Q3. What is MobileNetV2 and what makes it suitable for this project?
**A.** MobileNetV2 (Sandler et al., 2018) is a lightweight CNN architecture designed for mobile and edge devices. Its key innovations are:
- **Depthwise Separable Convolutions:** Factor a standard conv into a depthwise conv (per-channel spatial filtering) and a 1×1 pointwise conv, reducing FLOPs by ~8–9×.
- **Inverted Residuals:** Expand low-dimensional features to high dimensions before the depthwise conv, then project back.
- **Linear Bottlenecks:** Avoid applying ReLU to the compressed bottleneck to prevent information loss.

It is suitable here because it runs efficiently on CPU, has strong ImageNet pretrained weights in Keras, and achieves competitive accuracy.

---

### Q4. Explain depthwise separable convolution.
**A.** A standard 3×3 convolution with M input channels and N output channels requires $D_K^2 \cdot M \cdot N \cdot D_F^2$ multiplications. Depthwise separable convolution splits this into:
1. **Depthwise conv:** Apply one 3×3 filter per input channel → M feature maps. Cost: $D_K^2 \cdot M \cdot D_F^2$.
2. **Pointwise conv:** Apply 1×1 convolution to combine channels → N output feature maps. Cost: $M \cdot N \cdot D_F^2$.

Total reduction factor: $\dfrac{1}{N} + \dfrac{1}{D_K^2} \approx \dfrac{1}{8}$ for 3×3 filters with large N.

---

### Q5. What is the ImageNet dataset?
**A.** ImageNet is a large visual database of over 14 million labelled images organised into 21,841 categories (synsets), with a widely used competition subset of 1.2M images and 1,000 categories (ILSVRC). CNNs pretrained on ImageNet learn rich hierarchical features that are highly transferable. MobileNetV2 pretrained on ImageNet achieves ~72% top-1 accuracy on ILSVRC.

---

### Q6. What preprocessing does MobileNetV2 require?
**A.** MobileNetV2 requires images to be:
1. **Resized** to 224 × 224 pixels (RGB, 3 channels).
2. **Scaled** from [0, 255] pixel range to **[-1, 1]** using the formula:
   $$x_{\text{normalised}} = \frac{x}{127.5} - 1$$
   
In Keras: `tf.keras.applications.mobilenet_v2.preprocess_input(img)` performs this automatically.

---

### Q7. Why must the same preprocessing be applied at inference as during training?
**A.** The model learned weights that expect inputs in a specific numerical range. Applying different preprocessing at inference (e.g., [0, 1] range instead of [-1, 1]) would cause a **distribution shift** between what the model was trained on and what it receives. The activation patterns in the base layers would be entirely different, producing random-looking outputs despite the model being well-trained.

---

### Q8. What is data leakage and how is it prevented in this project?
**A.** Data leakage occurs when information from the test set (or future data) inadvertently influences the model during training. This leads to overly optimistic evaluation metrics. Prevention measures in this project:
1. **Strict split:** All images are split into train/val/test *before* any processing.
2. **No overlap check:** The code verifies that no image path appears in more than one split.
3. **Test set isolation:** The test set is *only* accessed during final evaluation, never for model selection or hyperparameter tuning.
4. **Augmentation only on training data:** Augmentation (flips, brightness) is never applied to val or test images.

---

### Q9. Explain the train/validation/test split and the purpose of each.
**A.**
| Split | Fraction | Purpose |
|-------|----------|---------|
| **Training** | ~70% | Model parameter optimisation via backpropagation |
| **Validation** | ~15% | Hyperparameter tuning, early stopping, model selection |
| **Test** | ~15% | Final, unbiased evaluation of the selected model |

The validation set acts as a proxy for the test set during training. Only after the best model is selected using the validation set is the test set evaluated.

---

### Q10. What is stratified splitting?
**A.** In stratified splitting, each split contains approximately the **same proportion of each class** as the full dataset. This is important when classes are imbalanced (as with Trash having fewer images). Without stratification, a random split might accidentally place all Trash images in one split, making training or evaluation unreliable.

---

### Q11. What is a confusion matrix?
**A.** A confusion matrix is a K×K table where entry (i, j) is the number of images belonging to class i that were predicted as class j. Diagonal entries represent correct predictions; off-diagonal entries represent misclassifications. It reveals:
- Which classes are confused with each other
- Whether misclassifications are systematic (model consistently confuses cardboard with paper)
- Class-level performance beyond overall accuracy

---

### Q12. Define Precision, Recall, and F1-Score.

**A.**
$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$
*Of all items predicted as class c, what fraction actually are class c?*

$$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$
*Of all items that actually are class c, what fraction did the model find?*

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
*Harmonic mean of precision and recall — penalises extreme imbalances between them.*

---

### Q13. What is the difference between Macro and Weighted F1-Score?
**A.**
- **Macro F1:** Average F1 across all classes with **equal weight** per class. Penalises poor performance on small classes (like Trash). Better when all classes are equally important.
- **Weighted F1:** Average F1 weighted by each class's **support** (number of samples). Classes with more samples contribute more. Better reflects overall system performance when class imbalance exists.

---

### Q14. What is overfitting and how is it addressed in this project?
**A.** Overfitting occurs when a model performs well on training data but poorly on unseen data — it has memorised the training set rather than learning generalizable patterns. Mitigations in this project:
- **Dropout (0.3):** Randomly disables 30% of neurons during training, preventing co-adaptation.
- **Batch Normalisation:** Stabilises training, acts as mild regularisation.
- **Early Stopping:** Halts training when validation accuracy stops improving.
- **Data Augmentation:** Artificially increases training set diversity.
- **Transfer Learning:** Pretrained features generalise better than randomly initialised weights.
- **Small learning rate in fine-tuning:** Prevents catastrophic forgetting of ImageNet features.

---

### Q15. What is the softmax activation and why is it used in the output layer?
**A.** Softmax converts the raw output logits $z_1, \ldots, z_K$ into a probability distribution:
$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$
Properties:
- All outputs are in (0, 1)
- All outputs sum to exactly 1
- The largest logit gets the highest probability
- Suitable for multi-class classification (one correct class per sample)

---

### Q16. What is categorical cross-entropy loss?
**A.** For one-hot labels $y$ and predicted probabilities $\hat{p}$:
$$\mathcal{L} = -\sum_{i=1}^{K} y_i \log(\hat{p}_i)$$
Since only one $y_i = 1$ (the correct class), this simplifies to: $\mathcal{L} = -\log(\hat{p}_{\text{true class}})$.
It heavily penalises confident wrong predictions (when $\hat{p}_{\text{true class}} \approx 0$, $\log \approx -\infty$) and rewards correct predictions being close to probability 1.

---

### Q17. What is the Adam optimiser?
**A.** Adam (Adaptive Moment Estimation) maintains separate adaptive learning rates for each parameter:
$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t \quad \text{(1st moment / mean)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \quad \text{(2nd moment / variance)}$$
$$\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

Advantages over SGD: handles sparse gradients, automatically adapts learning rate per parameter, robust to hyperparameter choice.

---

### Q18. What is GlobalAveragePooling2D and why is it used?
**A.** GlobalAveragePooling2D computes the **spatial average** of each feature map. If the feature map has shape (H', W', C), it outputs a vector of shape (C,) by averaging all H'×W' values for each channel. Advantages:
- Dramatically reduces parameter count compared to a Flatten + Dense layer
- Introduces more spatial invariance
- Acts as a regulariser, reducing overfitting
- Matches the expected input to the classification head in transfer learning

---

### Q19. What is EarlyStopping and ReduceLROnPlateau?
**A.**
- **EarlyStopping:** Monitors a metric (e.g., `val_accuracy`). If the metric does not improve for `patience` epochs, training is stopped and the best weights are restored. This prevents overfitting and saves computation.
- **ReduceLROnPlateau:** Monitors `val_loss`. If it does not improve for `patience` epochs, the learning rate is reduced by a `factor` (e.g., 0.5). This allows the optimiser to fine-tune in a smaller neighbourhood when convergence slows.

---

### Q20. What is data augmentation?
**A.** Data augmentation is a regularisation technique that artificially expands the effective training set by applying label-preserving transformations to training images:
- Horizontal flip (a plastic bottle is still plastic when flipped)
- Brightness/contrast/saturation perturbation (same object under different lighting)
- Zoom/crop (same object at different scales)

Augmentation is applied **only during training**, not to validation or test sets. It helps the model learn transformation-invariant representations and reduces overfitting.

---

### Q21. What is Grad-CAM and how is it implemented?
**A.** Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017) visualises **which image regions** most influenced a prediction. Steps:
1. Select the last convolutional layer.
2. Compute the gradient of the predicted class score with respect to the feature map activations.
3. Global-average-pool the gradients across the spatial dimensions to get importance weights.
4. Weight the feature maps by these importance weights and apply ReLU.
5. Upsample to the original image size and overlay as a heatmap.

The heatmap highlights regions the model "looks at" — interpretable, useful for debugging and demonstration.

---

### Q22. How does the two-phase training strategy work?
**A.**
**Phase 1 — Head Training:**
- Freeze all MobileNetV2 base layers (set `trainable=False`)
- Only train the new classification head: GAP → Dense(128) → BatchNorm → Dropout → Dense(6)
- Use Adam with lr=0.001
- Fast convergence (the base features are already meaningful)

**Phase 2 — Fine-Tuning:**
- Unfreeze upper MobileNetV2 layers (from layer 100 onward, ~55 layers)
- Train end-to-end with Adam at lr=0.0001 (10× lower)
- Allows upper base layers to adapt to waste image domain
- Lower LR prevents destroying pretrained lower-level features

---

### Q23. What is ROC-AUC and when is it applicable?
**A.** ROC-AUC (Receiver Operating Characteristic — Area Under Curve) plots True Positive Rate vs. False Positive Rate at different classification thresholds. For multi-class problems, it is computed in a **one-vs-rest** fashion: each class is treated as positive vs. all others. AUC = 0.5 means random performance; AUC = 1.0 means perfect. It is applicable when class probabilities are available and when the dataset is not extremely imbalanced. For highly imbalanced classes, Precision-Recall AUC is more informative.

---

### Q24. What are the limitations of this waste classification system?
**A.**
1. **Domain gap:** Trained on Kaggle images; real-world performance may vary.
2. **Class imbalance:** Trash is underrepresented, likely leading to lower recall on trash.
3. **No contamination detection:** Cannot determine if a recyclable item is contaminated.
4. **Local recycling rules:** Guidance is generic; actual rules vary by municipality.
5. **Single-object assumption:** Works best with one dominant waste item per image.
6. **Ambiguous categories:** Composites (e.g., plastic-coated cardboard) may be misclassified.
7. **CPU inference speed:** ~1–3 seconds per image on standard CPU hardware.

---

### Q25. How would you deploy this system for production use?
**A.** Potential deployment pathways:
1. **Cloud web service:** Containerise with Docker, deploy on AWS/GCP/Azure with a REST API (Flask/FastAPI) behind a load balancer.
2. **Mobile app:** Export model to TensorFlow Lite (.tflite), integrate into Android/iOS apps for on-device inference.
3. **Edge device:** Use TensorFlow Lite or ONNX on Raspberry Pi or NVIDIA Jetson for smart waste bins.
4. **Industrial system:** Process conveyor belt video streams using a camera + embedded system for automated sorting.

Production considerations:
- Model versioning and rollback
- Input validation and error handling
- Monitoring inference latency and accuracy over time
- Regular retraining as new waste types emerge
- Data privacy (no image storage without consent)
