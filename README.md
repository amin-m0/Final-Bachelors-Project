# Automated Multi-Label Thoracic Pathology Classification from Chest Radiographs

An end-to-end deep learning system for multi-label classification of 14 thoracic pathologies from chest X-rays, trained on the **NIH ChestX-ray14** dataset. The project combines an **EfficientNet-B2** PyTorch backend (with post-hoc calibration, Test-Time Augmentation, Grad-CAM explainability, and human-in-the-loop fine-tuning) with an interactive **Next.js** web interface.

---

## Key Features

* **Multi-Label Classification (14 Pathologies):** Detects *Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax,* and *Pleural Thickening*.
* **Imbalance-Aware Training:** Built on pretrained **EfficientNet-B2** with a custom regularized classification head, **Asymmetric Loss** ($\gamma_- = 4, \gamma_+ = 1$), `AdamW`, Cosine Annealing with Warm Restarts, and Automatic Mixed Precision (AMP).
* **Calibration & Evaluation:** Post-hoc per-class temperature scaling, composite F1/ROC-AUC threshold optimization, 4-pass Test-Time Augmentation (TTA), and Grad-CAM visual explainability.
* **Human-in-the-Loop Fine-Tuning:** Clinicians or users can flag incorrect predictions through the web UI; corrected labels are logged and used by `fine_tune.py` to iteratively adapt the model.
* **Full-Stack Web App:** Flask REST API (`backend/`) paired with a Next.js, TypeScript, and Tailwind CSS (`frontend/`) dashboard featuring image upload, probability readouts, heatmap overlays, and a feedback dialog.

---

## Project Structure

```text
.
├── backend/
│   ├── app.py                  # Flask REST API (/predict, /feedback, /health)
│   ├── model2.py               # EfficientNet-B2 training, calibration, TTA & Grad-CAM
│   ├── fine_tune.py            # Human-in-the-loop fine-tuning on corrected feedback
│   ├── requirements.txt        # Python dependencies
│   └── models/
│       └── optimal_thresholds.npy
└── frontend/
    ├── app/                    # Next.js App Router pages & layouts
    ├── components/             # UI components (heatmap overlay, feedback dialog, etc.)
    ├── hooks/                  # Custom React hooks
    ├── lib/                    # Utility functions
    ├── styles/                 # Tailwind / global CSS
    └── package.json            # Node.js dependencies
```

---

## Results

Evaluated on the NIH ChestX-ray14 dataset, the EfficientNet-B2 pipeline achieved a macro validation ROC-AUC of **0.81–0.82** (macro F1: **0.40–0.42**), outperforming the original Wang et al. (2017) baseline across representative pathologies:

| Pathology | Proposed Model (Validation AUC) | Wang et al. (2017) (Test AUC) |
| :--- | :---: | :---: |
| **Atelectasis** | 0.78 – 0.80 | 0.70 |
| **Cardiomegaly** | 0.84 – 0.85 | 0.81 |
| **Effusion** | 0.82 – 0.83 | 0.78 |
| **Infiltration** | 0.70 – 0.72 | 0.66 |
| **Mass** | 0.81 – 0.82 | 0.79 |
| **Pneumonia** | 0.69 – 0.71 | 0.66 |
| **Pneumothorax** | 0.79 – 0.81 | 0.79 |

---

## How to Run

### Prerequisites
* **Python 3.9+** (CUDA-enabled GPU recommended for training/inference)
* **Node.js 18+** and **npm**
* Trained model weights (`.pth`) — *download from [Releases / Google Drive Link] and place in `backend/models/`*

---

### 1. Start the Backend (Flask API)

```bash
cd backend

# Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Before starting the server, update `MODEL_PATH`, `THRESHOLDS_PATH`, and `FEEDBACK_DIR` in `backend/app.py` to match your local model location, then run:

```bash
python app.py
```

The API will start at `http://localhost:5000`.

---

### 2. Start the Frontend (Next.js)

Open a second terminal:

```bash
cd frontend

# Install dependencies
npm install

# Run the development server
npm run dev
```

Open `http://localhost:3000` in your browser to upload chest X-rays, inspect predictions, and submit feedback.

---

### 3. Training & Fine-Tuning (Optional)

* **Train from scratch:** Download the NIH ChestX-ray14 dataset (`Data_Entry_2017.csv` and images), update the paths in `CONFIG` inside `backend/model2.py`, and run:
  ```bash
  python backend/model2.py
  ```
* **Fine-tune on user feedback:** Once incorrect predictions have been submitted via the web UI (saved to `backend/feedback_data/incorrect/corrected_labels.csv`), run:
  ```bash
  python backend/fine_tune.py
  ```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns server status, loaded model state, and active device (`cuda`/`cpu`) |
| `POST` | `/predict` | Accepts an X-ray image (`file`) and returns probabilities, predicted pathologies, and heatmap regions |
| `POST` | `/feedback` | Saves a misclassified image and corrected labels (`actual_labels`) for continual fine-tuning |

---

## Dataset & Attribution

This project uses the **NIH ChestX-ray14** dataset provided by the [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC):

> Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3462–3471.

---

## Disclaimer

This software is developed strictly for **academic and research purposes** and is not intended for clinical diagnosis or medical decision-making.
