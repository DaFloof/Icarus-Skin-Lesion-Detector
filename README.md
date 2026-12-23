---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: image-classification
language:
- en
tags:
- dermatology
- skin-cancer
- skin-lesion
- medical-imaging
- melanoma
- basal-cell-carcinoma
- squamous-cell-carcinoma
- actinic-keratosis
- nevus
- dermoscopy
- skin-disease
- cancer
- cancer-ai
- skin-cancer-ai
- medical-ai
- ham10000
- isic
- fitzpatrick17k
- healthcare
metrics:
- accuracy
---


# Icarus Skin Lesion Detector

**Model Name:** Icarus\
**Author:** Akhil Chevireddy and Ethan Jauss\
**License:** CC BY-NC-SA 4.0\
**Framework:** PyTorch\
**Model Type:** CNN (Convolutional Neural Network)\
**Task:** Image classification\
**Weights:** model/model.pt (2.2 GB)

## Model Summary

The model looks at a photo of a skin spot and names the most likely of 6 diagnoses:

| Code |         Diagnosis       |    Cancer?    |
| :---: | :---: | :---: |
|  MEL |         Melanoma        |      Yes      |
|  BCC |   Basal cell carcinoma  |      Yes      |
|  SCC | Squamous cell carcinoma |      Yes      |
|  NEV |       Mole (nevus)      |      No       |
|  SEK |   Seborrheic keratosis  |      No       |
|  ACK |    Actinic keratosis    | Pre-Cancerous |

The model also provides the chance that the lesion is cancerous and places the result into one of 4 risk levels: 
"Not dangerous"
"Unlikely it is dangerous, but get it checked by a doctor" 
"Likely dangerous, get it checked by a doctor"
"Highly likely cancer, see a doctor soon"
The model is trained so that any doubt of cancer will prevent the "Not Dangerous" diagnosis to avoid false assurance.

## Training details

**Datasets:** HAM10000, PAD-UFES-20, ISIC Archive, Fitzpatrick17k, MED-NODE\
**Training Images:** 28,342\
**Validation Images:** 6,883\
**Optimizer:** AdamW\
**Loss Function:** Cross-entropy\
**Batch Size:** 32\
**Learning Rate:** 0.0001 with decay\
**Epochs:** 20, stopped early after 6 epochs with no improvement\
**Data Augmentation:** flips, rotation, random crop and zoom, small color changes, slight blur\
**Normalization:** ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225]

### Performance

Accuracy at telling cancer from not cancer (percentage results stem from accuracy on a separate testing set, not training images):

| Test set | Accuracy |
|:---:|:---:|
| Fitzpatrick17k | 98.3% |
| PAD-UFES-20 | 85.2% |
| HAM10000 | 83.1% |
| MED-NODE | 82.4% |
| ISIC clinical photos | 82.0% |
| ISIC dermatoscope photos | 80.9% |

The model achieved up to 98.3% accuracy on certain datasets, and a mean accuracy of 82.0%
Fewer than 1 in 200 cancers were labeled "Not dangerous" on any test set.

## Usage

### Launch the Model (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DaFloof/Icarus-Skin-Lesion-Detector/blob/main/Icarus_Colab.ipynb)

### Or Launch the Model Locally

Install the requirements first:

```bash
pip install torch torchvision scikit-learn pillow huggingface_hub
```

### 1. Load the model

```python
import numpy as np
import torch
import torchvision
from huggingface_hub import hf_hub_download

path = hf_hub_download("akhilchevireddy/Icarus-Skin-Lesion-Detector", "model/model.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bundle = torch.load(path, map_location="cpu", weights_only=False)


def build(arch, outputs):
    net = torchvision.models.get_model(arch, weights=None)
    last = net.classifier[-1]
    net.classifier[-1] = torch.nn.Linear(last.in_features, outputs) if outputs else torch.nn.Identity()
    return net


n = len(bundle["diagnoses"])
detectors = {}
for name, states in bundle["detectors"].items():
    nets = []
    for state in states:
        net = build(bundle["detector_specs"][name]["arch"], n + 1)
        net.load_state_dict(state)
        nets.append(net.to(device).eval())
    detectors[name] = nets

embedder = build(bundle["embedder_arch"], 0)
embedder.load_state_dict(bundle["embedder"])
embedder = embedder.to(device).eval()
hf_hub_download("akhilchevireddy/Icarus-Skin-Lesion-Detector", "config.json")
```

### 2. Preprocess the input image

```python
from PIL import Image, ImageOps
from torchvision.transforms import v2


def preprocess_image(image_path, size):
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    side = int(round(size * 8 / 7 / 32)) * 32
    scale = side / min(image.size)
    image = image.resize((max(side, round(image.width * scale)), max(side, round(image.height * scale))),
                         Image.LANCZOS)
    transform = v2.Compose([
        v2.ToImage(),
        v2.Resize(size, antialias=True),
        v2.CenterCrop(size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(bundle["mean"], bundle["std"]),
    ])
    return transform(image).unsqueeze(0)
```

### 3. Run prediction

```python
@torch.no_grad()
def run(nets, x):
    x = x.to(device)
    views = torch.cat((x, x.flip(3), x.flip(2), x.flip(2, 3)))
    return torch.stack([net(views).float().mean(0, keepdim=True) for net in nets]).mean(0).cpu().numpy()


def probabilities(classifier, features):
    out = np.zeros((1, n))
    out[:, classifier.classes_] = classifier.predict_proba(features)
    return out


def predict(image_path):
    images = {size: preprocess_image(image_path, size) for size in (224, 384)}
    opinions = {}
    for name, nets in detectors.items():
        raw = run(nets, images[bundle["detector_specs"][name]["size"]])
        diagnosis = np.exp(raw[:, :n]) / np.exp(raw[:, :n]).sum(1, keepdims=True)
        opinions[name] = (diagnosis, 1 / (1 + np.exp(-raw[:, n])))
    forest = probabilities(bundle["forest"], run([embedder], images[224]))
    is_cancer = np.array([d in bundle["malignant"] for d in bundle["diagnoses"]])
    opinions["forest"] = (forest, forest[:, is_cancer].sum(1))

    columns = []
    for name in bundle["inputs"]:
        diagnosis, cancer = opinions[name]
        cancer = np.clip(cancer, 1e-4, 1 - 1e-4)
        columns += [np.log(cancer / (1 - cancer)), np.log(np.clip(diagnosis, 1e-4, 1))]
    columns.append(np.zeros((1, 3 + len(bundle["body_regions"]) + len(bundle["questions"]))))
    features = np.column_stack(columns)

    diagnosis = probabilities(bundle["checkers"]["diagnosis"], features)[0]
    cancer = bundle["checkers"]["malignant"].predict_proba(features)[0, 1]
    t = bundle["thresholds"]
    level = int(np.digitize(cancer, [t["safe"], t["flag"], t["high"]]))
    if level == 0 and max(opinions[name][1][0] for name in detectors) >= 0.5:
        level = 1
    top = bundle["diagnoses"][diagnosis.argmax()]
    level = max(level, bundle["diagnosis_category"][top])
    return {
        "risk_level": bundle["categories"][level],
        "diagnosis": bundle["diagnosis_names"][top],
        "cancer_probability": round(float(cancer), 4),
        "probabilities": {d: round(float(p), 4) for d, p in zip(bundle["diagnoses"], diagnosis)},
    }


print(predict("example.jpg"))
```

## Limitations

- **This model is not a medical device and cannot officially diagnose anything. If a spot on your skin worries you, always see a doctor. A medical professional's advice should always outweigh the advice of this model.**
- The model is tuned to only sort into one of the six categories listed above. Other lesions or skin conditions, such as a rash, wart, or other type of skin lesion, get forcefully sorted into one of those categories.
- The model was trained to be extremely cautious and therefore sends many harmless spots to a doctor.
- Blurry, dark, or overexposed photos will cause the model to give less reliable results.

## Acknowledgments

Datasets: HAM10000, PAD-UFES-20, the ISIC Archive, Fitzpatrick17k and MED-NODE
Frameworks: PyTorch, torchvision, and scikit-learn
