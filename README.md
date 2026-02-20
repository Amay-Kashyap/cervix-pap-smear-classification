# PAP Smear Cell Classification - Data Pipeline

A preprocessing pipeline for classifying cervical cytology (PAP smear) images using the [SIPaKMeD dataset](https://www.cs.uoi.gr/~marina/sipakmed.html). The pipeline organizes raw microscopy images into train/val/test splits and applies medical image preprocessing techniques to prepare them for deep learning.

## Cell Types

The SIPaKMeD dataset contains 5 categories of cervical cells:

| Category | Description |
|---|---|
| **Dyskeratotic** | Abnormal cells indicating potential malignancy |
| **Koilocytotic** | HPV-affected cells with perinuclear clearing |
| **Metaplastic** | Cells undergoing squamous metaplasia |
| **Parabasal** | Small round cells from deeper epithelial layers |
| **Superficial-Intermediate** | Normal mature squamous cells |

## Project Structure

```
cervix_project/
├── src/
│   ├── organize_sipakmed.py    # Split raw data into train/val/test
│   ├── preprocess_images.py    # Image preprocessing pipeline
│   └── verify_setup.py         # Validate data organization
├── data/
│   ├── raw/sipakmed/           # Original SIPaKMeD images (not tracked)
│   ├── processed/              # Organized train/val/test splits (not tracked)
│   └── preprocessed/           # Preprocessed .npy arrays (not tracked)
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the SIPaKMeD dataset

Download from [SIPaKMeD](https://www.cs.uoi.gr/~marina/sipakmed.html) and place the cell category folders into `data/raw/sipakmed/`:

```
data/raw/sipakmed/
├── Dyskeratotic/
├── Koilocytotic/
├── Metaplastic/
├── Parabasal/
└── Superficial-Intermediate/
```

### 3. Organize the dataset

```bash
python src/organize_sipakmed.py
```

This splits the images into 60% train / 20% val / 20% test under `data/processed/`.

### 4. Verify the setup

```bash
python src/verify_setup.py
```

### 5. Preprocess images

```bash
python src/preprocess_images.py
```

This applies the following pipeline to each image:
- **Stain normalization** - LAB color space CLAHE to correct lab-to-lab color variation
- **Background removal** - HSV thresholding to remove white slide background
- **Contrast enhancement** - CLAHE on the luminance channel
- **Resize** to 512x512
- **Pixel normalization** to [0, 1] float32

Output is saved as `.npy` files under `data/preprocessed/`.

## Configuration

All scripts have path constants at the top of each file. Update them to match your environment. Both Windows and Mac/Linux path examples are provided (commented).

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy
