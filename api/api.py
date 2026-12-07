"""API to classify and resize images with FastAPI"""

import io
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib import classifier

app = FastAPI(
    title="Pet breed classifier API",
    description="API to predict the breed of a cat or a dog and to resize images",
    version="1.0.0",
)

# The path is built from this file so that the API works from any folder
TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Show the home page"""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Tell if the API is running"""
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Predict the class of the uploaded image"""
    try:
        image = Image.open(file.file)
    except UnidentifiedImageError as error:
        raise HTTPException(
            status_code=400, detail="The file is not an image"
        ) from error
    label = classifier.predict(image)
    return {"label": label}


@app.post("/resize")
def resize(
    file: UploadFile = File(...), width: int = Form(...), height: int = Form(...)
):
    """Resize the uploaded image and return it"""
    try:
        image = Image.open(file.file)
    except UnidentifiedImageError as error:
        raise HTTPException(
            status_code=400, detail="The file is not an image"
        ) from error
    image = image.convert("RGB")
    try:
        resized_image = classifier.resize(image, width, height)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    buffer = io.BytesIO()
    resized_image.save(buffer, format="JPEG")
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


if __name__ == "__main__":
    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
