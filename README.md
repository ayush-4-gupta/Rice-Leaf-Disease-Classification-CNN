# Rice Leaf Disease Classification (PRCP-1001)

A deep learning computer vision project that classifies rice leaf diseases into **3 balanced classes** (120 images total: 40 per class) by comparing a **Custom CNN** built from scratch against **MobileNetV2** using Transfer Learning.

## Key Highlights
- **Dataset:** 120 rice leaf images across 3 disease classes (40 images per class), split 80% training (96 images) / 20% validation (24 images)
- **Data Augmentation:** Pixel normalization (`1./255`), random rotations (`25°`), zoom (`0.2`), and horizontal/vertical flips via `ImageDataGenerator` to prevent overfitting on a small dataset
- **Models Compared:**
  - **Custom CNN:** 2 Conv2D + MaxPooling blocks, Flatten, Dense(64), Dropout(0.5), Softmax(3) — trained for 20 epochs
  - **MobileNetV2 (Transfer Learning):** Frozen ImageNet weights + GlobalAveragePooling2D, Dropout(0.3), Dense(64), Softmax(3) — trained for 15 epochs

## Model Comparison

| Model | Validation Accuracy | Remarks |
| :--- | :---: | :--- |
| **MobileNetV2 (Transfer Learning)** | **~90%+** | Pre-trained ImageNet features generalize well on limited data |
| Custom CNN (From Scratch) | ~60%–70% | Overfits due to small sample size (120 images) |

## Recommendation
**MobileNetV2** is recommended for deployment because it is lightweight (~2.2M parameters), fast, and well-suited for running locally on mobile or low-cost field devices without requiring heavy cloud infrastructure.

## How to Run
1. Clone this repository:
   ```bash
   git clone [https://github.com/ayush-4-gupta/Rice-Leaf-Disease-Classification-CNN.git](https://github.com/ayush-4-gupta/Rice-Leaf-Disease-Classification-CNN.git)
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the notebook in Jupyter—it automatically downloads and extracts `PRCP-1001-RiceLeaf.zip`.

## Author
**Ayush Gupta** — QA Engineer | IBAC Certified Data Scientist & AI Engineer  
[GitHub](https://github.com/ayush-4-gupta)
