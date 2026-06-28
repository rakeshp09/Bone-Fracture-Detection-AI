# Bone Fracture Detection using CNN

## Overview

This project implements a Convolutional Neural Network (CNN) to classify X-ray images as either **fracture** or **normal**.

## Dataset

The dataset is **not included** in this repository because of its size.

After downloading the dataset, create the following folder structure:

```text
Dataset/
├── fracture/
└── normal/
```

You can also place any image you want to test inside the `Dataset` folder.

## Files

* `model.py` – Trains the CNN model.
* `test.py` – Loads the trained model and predicts whether an X-ray is fractured or normal.
* `array.py` – Creates image and label arrays.
* `Bone.h5` – Trained CNN model.
* `array/images.p` – Saved image data.
* `array/labels.p` – Saved labels.

## Requirements

Install the required packages:

```bash
pip install -r requirement.txt
```

## Run

Train the model:

```bash
 model.py
```

Test the model:

```bash
 test.py
```

## Output

The model predicts one of the following classes:

* Fracture
* Normal


