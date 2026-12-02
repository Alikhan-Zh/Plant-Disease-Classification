
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from PIL import Image
import io

from model import predict_image, MODEL_CONFIGS


app = FastAPI(title="Plant Disease Classification API")


@app.get("/")
def home():
    return {
        "message": "Plant Disease Classification API is running",
        "available_models": list(MODEL_CONFIGS.keys())
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("MobileViT-XXS")
):
    try:
        if model_name not in MODEL_CONFIGS:
            raise HTTPException(
                status_code=400,
                detail="Unknown model selected"
            )

        image_bytes = await file.read()
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        result = predict_image(image, model_name)

        return {
            "filename": file.filename,
            "model": result["model"],
            "prediction": result["prediction"],
            "top_3": result["top_3"],
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
