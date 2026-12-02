# 🌿 AI-Based Plant Disease Detection System

A deep-learning system that identifies plant diseases from leaf images using a
Convolutional Neural Network (CNN) built with TensorFlow/Keras, served through
a Flask web app.

---

## 📁 Project Structure

```
plant-disease-detector/
├── data/
│   ├── train/                 # training images, one folder per class
│   │   ├── Tomato___healthy/
│   │   ├── Tomato___Early_blight/
│   │   └── ...
│   └── valid/                 # validation images, same folder structure
├── model/
│   ├── build_model.py         # CNN architecture (custom + transfer learning)
│   └── plant_disease_model.h5 # saved trained model (created after training)
├── utils/
│   └── preprocess.py          # image loading/prediction helpers
├── static/
│   └── uploads/               # uploaded images (web app)
├── templates/
│   └── index.html             # web UI
├── train.py                   # training script
├── predict.py                 # CLI single-image prediction
├── app.py                     # Flask web application
├── class_indices.json         # generated after training (label map)
├── requirements.txt
└── README.md
```

---

## 1. Get a Dataset

This project is designed for the **PlantVillage** dataset (the most common
public dataset for this exact project — ~54,000 leaf images, 38 classes of
healthy/diseased leaves across 14 crop species).

Download it from one of:
- Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease
- Kaggle (color/gray/segmented variants): https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset

After downloading, arrange it like this (this is the standard Keras
`ImageDataGenerator` / `image_dataset_from_directory` format):

```
data/train/<ClassName>/img1.jpg
data/train/<ClassName>/img2.jpg
data/valid/<ClassName>/img1.jpg
...
```

Each `<ClassName>` folder = one disease category (e.g. `Potato___Late_blight`,
`Corn_(maize)___Common_rust`, `Tomato___healthy`). If your dataset only has one
folder, split it 80/20 into `train`/`valid` — a helper is included below.

### Optional: auto-split a single folder into train/valid
```bash
python utils/split_dataset.py --source path/to/PlantVillage --dest data --split 0.8
```

---

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Train the model

```bash
python train.py --epochs 15 --batch-size 32 --img-size 160
```

This will:
- Load images from `data/train` and `data/valid`
- Build a CNN (or MobileNetV2 transfer-learning model — see `--architecture`)
- Train with data augmentation
- Save the best model to `model/plant_disease_model.h5`
- Save the label map to `class_indices.json`
- Save accuracy/loss plots to `training_history.png`

Use transfer learning (recommended — much higher accuracy, faster to train):
```bash
python train.py --architecture mobilenet --epochs 10
```

---

## 4. Predict on a single image (CLI)

```bash
python predict.py --image path/to/leaf.jpg
```

Output:
```
Predicted class : Tomato___Early_blight
Confidence      : 96.42%
Top-3 predictions:
  1. Tomato___Early_blight        96.42%
  2. Tomato___Late_blight          2.10%
  3. Tomato___healthy              0.88%
```

---

## 5. Run the web app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, upload a leaf photo, and
get an instant diagnosis with confidence score and a short care recommendation.

---

## 🧠 How it works

1. **Preprocessing**: images are resized (default 160×160), normalized to
   [0,1], and augmented during training (rotation, flip, zoom, shift) to
   improve generalization.
2. **Model**: two options in `model/build_model.py`
   - `simple_cnn`: a from-scratch 4-block CNN (Conv2D + BatchNorm + MaxPool),
     good for learning/demo purposes and smaller datasets.
   - `mobilenet`: MobileNetV2 pretrained on ImageNet with a custom
     classification head — transfer learning gives much higher accuracy with
     less data/training time. **Recommended for real use.**
3. **Training**: `train.py` uses `ImageDataGenerator` for augmentation,
   `EarlyStopping` + `ReduceLROnPlateau` + `ModelCheckpoint` callbacks.
4. **Inference**: `predict.py` / `app.py` load the saved `.h5` model and
   `class_indices.json` label map to turn model output into a human-readable
   disease name + confidence + top-3 alternatives.

---

## 📊 Expected results

With the full PlantVillage dataset (38 classes) and MobileNetV2 transfer
learning, validation accuracy typically reaches **95–99%** within 10 epochs,
since the classes are visually distinct and the dataset is clean.

---

## 🔧 Customization ideas
- Swap MobileNetV2 for EfficientNetB0/ResNet50 in `model/build_model.py`
- Add Grad-CAM visualization to highlight the diseased leaf region
- Deploy `app.py` to Render/Railway/Heroku, or convert the model to
  TensorFlow Lite for a mobile app
- Add a treatment-recommendation dictionary (`utils/remedies.py` included as
  a starter) keyed by class name

---

## ⚠️ Notes
- If you don't have a GPU, training the `simple_cnn` on a subset of classes
  first is a good sanity check before running the full dataset.
- The `.h5` model file is not included in this bundle (you train it yourself)
  since trained weights depend on your dataset.
