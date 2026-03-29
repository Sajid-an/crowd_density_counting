# Crowd Density Estimator

A deployed computer vision system that estimates crowd density from images using a custom-trained deep learning model. Upload an image and get back a predicted crowd count along with a colour-coded density map.

Developed during an internship at NRSC (ISRO) and deployed as a production REST API.

---

## How It Works

1. User uploads an image via the API
2. Image is preprocessed and passed through a scaled-down VGGNet with a custom attention mechanism
3. The model generates a density map — each pixel represents the estimated crowd density at that location
4. The density map is summed to produce the final crowd count
5. A side-by-side visualization of the original image and density map is returned

---

## Model Architecture

- Base: Scaled-down VGGNet (significantly fewer parameters than VGG16/VGG19)
- Custom attention mechanism for focusing on crowd regions
- Dual-branch backend: attention map branch + density map branch
- Scale selector for handling sparse to ultra-dense crowd scenarios
- Trained on ShanghaiTech dataset

### Performance vs Full VGG Models

| Model | MAE (dense scenes) | Parameters |
|-------|-------------------|------------|
| VGG16 | ~142 | Full |
| VGG19 | ~173 | Full |
| This model | ~98-100 | Fraction |

Outperforms both full VGG models at a fraction of the compute cost.

---

## Features

- Custom attention mechanism — focuses computation on crowd-dense regions
- Cross-domain generalisation — validated on Indian crowd scenarios without retraining
- Density map visualisation — jet-coloured heatmap showing crowd distribution
- REST API — fully documented with Swagger UI at `/docs`
- Docker deployed — containerized and live on HuggingFace Spaces
- Model weights hosted on HuggingFace Model Hub

---

## Tech Stack

- PyTorch — model architecture and inference
- VGGNet — backbone feature extractor
- Custom attention mechanism — spatial attention for crowd regions
- FastAPI — REST API backend
- HuggingFace Spaces — deployment platform
- HuggingFace Model Hub — model weights hosting
- Docker — containerized deployment

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict/` | Upload an image, get count + density map |
| GET | `/health/` | Check API status |

Full interactive docs at `/docs` when running.

---

## Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/crowd_counting
cd crowd_counting
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up HuggingFace token
Create a `.env` file:
```
HF_TOKEN=your_huggingface_token
```

The model weights are loaded automatically from HuggingFace Model Hub at runtime.

### 5. Run the API
```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` and upload an image via the `/predict/` endpoint.

---

## Example Usage
```bash
curl -X POST "http://localhost:8000/predict/" \
  -F "file=@crowd_image.jpg"
```

Returns a PNG image showing the original image alongside the density map, with the predicted count in the title.

---

## Research Background

This model was developed and validated at NRSC (National Remote Sensing Centre, ISRO) for crowd density estimation in Indian public spaces. Key findings:

- Achieved MAE ~98-100 on dense crowd scenes (ShanghaiTech Part A)
- Outperformed full VGG16 and VGG19 baselines
- Successfully generalised to unseen Indian crowd datasets without retraining
- Demonstrated strong cross-domain robustness

---

## Live Demo

[Try it on HuggingFace Spaces](https://sanji02-crowd-counting.hf.space/docs)

---

## Author

**Sajid Ahmed Ansari**
Master of IT (AI) · Macquarie University, Sydney
[LinkedIn](https://linkedin.com/in/sajidahmedansari)