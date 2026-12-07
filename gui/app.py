"""Gradio interface that sends an image to the API and shows the predicted breed"""

import os

import gradio as gr
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def predict_breed(image_path):
    """Send the image to the /predict endpoint of the API and return the breed"""
    if image_path is None:
        return "Please upload an image"
    try:
        with open(image_path, "rb") as image_file:
            # Long timeout because the API can take up to a minute to wake up on Render
            response = requests.post(
                API_URL + "/predict", files={"file": image_file}, timeout=90
            )
    except requests.exceptions.RequestException:
        return "Error: the API did not answer, try again in a minute"
    if response.status_code != 200:
        return "Error " + str(response.status_code) + ": the API could not predict"
    return response.json()["label"]


demo = gr.Interface(
    fn=predict_breed,
    inputs=gr.Image(type="filepath", label="Picture of a cat or a dog"),
    outputs=gr.Textbox(label="Predicted breed"),
    title="Pet breed classifier",
    description="Upload a picture of a cat or a dog to get its breed. "
    "The first prediction can take up to a minute if the API is asleep.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
