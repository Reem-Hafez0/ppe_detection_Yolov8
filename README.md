# Workplace Safety PPE Detection

A Streamlit application that detects personal protective equipment (PPE) in
images using a custom-trained YOLOv8 model. It can also check whether selected
PPE items are present and show an annotated image with detection details.

## Live demo

[PPE Detection YOLOv8](https://ppedetectionyolov8.streamlit.app/)

## What the app does

- Accepts JPG, JPEG, and PNG uploads, or captures an image using the camera.
- Detects eight classes: Boots, Ear-protection, Glass, Glove, Helmet, Mask,
  Person, and Vest.
- Lets users adjust the confidence and IoU thresholds.
- Displays detection counts, classes, average confidence, inference time, and
  a per-class summary.
- Optionally checks selected required PPE items and flags items not detected.
- Lets users download the annotated image.

## Results

The model was fine-tuned from pretrained YOLOv8s weights for 50 epochs at an
image size of 640 and batch size of 16. Evaluation on the held-out test split
reported the following aggregate metrics:

| Metric | Score |
| --- | ---: |
| Precision | 0.961 |
| Recall | 0.932 |
| mAP@50 | 0.967 |
| mAP@50–95 | 0.797 |

The test split contained 161 images and 716 labeled instances. The notebook's
per-class test output lists Boots, Helmet, Person, and Vest.

### Training curves

![YOLOv8 training and validation metrics](results/results.png)

### Confusion matrix

![PPE detection confusion matrix](results/confusion_matrix.png)

### Example predictions

![Example model predictions on validation images](results/val_batch0_pred.jpg)

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The execution-policy command applies only to the current PowerShell session.
Alternatively, activate the environment from Command Prompt with
`venv\Scripts\activate.bat`.

The app loads model weights from `models/best.pt`; keep that file in place
before starting the app.

## Training

The training notebook is [Train.ipynb](Train.ipynb). It downloads version 2 of
the [PPE dataset on Roboflow Universe](https://universe.roboflow.com/siabar/ppe-plsuk/dataset/2),
then fine-tunes YOLOv8s with Ultralytics. The dataset is listed as CC BY 4.0
in its metadata; see the dataset page for attribution and license details.

## Project structure

```text
.
├── app.py
├── models/
│   └── best.pt
├── results/
│   ├── confusion_matrix.png
│   ├── results.png
│   └── val_batch0_pred.jpg
├── Train.ipynb
└── requirements.txt
```
