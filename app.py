from fastapi import FastAPI
from api.models.sentiment import PredictRequest, PredictResponse
from tokenizers import Tokenizer
from src.scripts.settings import Settings
import onnxruntime as ort
import numpy as np
from cleantext import clean
from mangum import Mangum


settings = Settings()

# If we already copy the models directory in the proposed Dockerfile from the labs
# I don't think we need to download and export the models again
# EDIT: after further tasks in the lab, I moved this part to a separate script -> prepare_models.py
# if os.getenv("EXPORT_MODELS") == "true":
#     download_models(settings)
#     export_classifier_to_onnx(settings)
#     export_model_to_onnx(settings)

tokenizer = Tokenizer.from_file(str(settings.onnx_tokenizer_path))
ort_session = ort.InferenceSession(settings.onnx_embedding_model_path)
ort_classifier = ort.InferenceSession(settings.onnx_classifier_path)

app = FastAPI()
handler = Mangum(app)

SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def predict_sentiment(cleaned_text: str) -> str:
    encoded = tokenizer.encode(cleaned_text)

    input_ids = np.array([encoded.ids])
    attention_mask = np.array([encoded.attention_mask])

    embedding_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    embeddings = ort_session.run(None, embedding_inputs)[0]

    classifier_input_name = ort_classifier.get_inputs()[0].name
    classifier_inputs = {classifier_input_name: embeddings.astype(np.float32)}
    prediction = ort_classifier.run(None, classifier_inputs)[0]

    return SENTIMENT_MAP.get(prediction[0], "unknown")


@app.get("/")
def welcome_root():
    return {"message": "Welcome to the ML API"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    prediction = predict_sentiment(clean(request.text))

    return PredictResponse(prediction=prediction)
