from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from model import load_model, device
from PIL import Image
from torchvision.transforms import functional as F
import torch
import matplotlib.pyplot as plt
import io

router = APIRouter()
model = load_model()

@router.post("/predict/")
async def predict_crowd(file: UploadFile = File(description="Upload a crowd image (jpg/png)")):
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="Only JPG and PNG images allowed")

    # read image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # preprocess
    resized = image.resize((400, 400), Image.BILINEAR)
    tensor = F.to_tensor(resized)
    tensor = F.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tensor = tensor.unsqueeze(0).to(device)

    # inference
    with torch.no_grad():
        outputs = model(tensor)
        density_map = outputs[0]
        count = int(density_map.sum().item())
        density_map = density_map.cpu().squeeze().numpy()

    # generate visualization
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(image)
    ax[0].set_title("Input Image")
    ax[0].axis("off")
    ax[1].imshow(density_map, cmap="jet")
    ax[1].set_title(f"Density Map — Count: {count}")
    ax[1].axis("off")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"X-Crowd-Count": str(count)}
    )

@router.get("/health/")
async def health():
    return {"status": "ok", "model": "crowd-density-vggsmall"}