from pathlib import Path


class Settings:
    BUCKET_NAME = "mlops-lab11-models-bartosz"
    CLASSIFIER_KEY = "classifier.joblib"
    CLASSIFIER_PATH = Path("model/classifier.joblib")

    ST_ZIP_KEY = "sentence_transformer.model.zip"
    ST_ZIP_PATH = Path("model/sentence_transformer.model.zip")
    ST_PATH = Path("model/sentence_transformer.model")

    onnx_classifier_path = Path("model/classifier.onnx")
    onnx_tokenizer_path = Path("model/tokenizer.json")
    onnx_embedding_model_path = Path("model/sentence_transformer.onnx")

    embedding_dim = 384
