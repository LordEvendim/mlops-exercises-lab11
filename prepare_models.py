from src.scripts.download_artifacts import download_models
from src.scripts.export_classifier_to_onnx import export_classifier_to_onnx
from src.scripts.export_sentence_transformer_to_onnx import export_model_to_onnx
from src.scripts.settings import Settings

settings = Settings()
download_models(settings)
export_classifier_to_onnx(settings)
export_model_to_onnx(settings)
