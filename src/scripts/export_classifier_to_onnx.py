import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from src.scripts.settings import Settings


def export_classifier_to_onnx(settings: Settings):
    print(f"Loading classifier from {settings.CLASSIFIER_PATH}...")
    classifier = joblib.load(settings.CLASSIFIER_PATH)

    initial_type = [("float_input", FloatTensorType([None, settings.embedding_dim]))]

    print("Converting to ONNX...")
    onnx_model = convert_sklearn(classifier, initial_types=initial_type)

    print(f"Saving ONNX model to {settings.onnx_classifier_path}...")

    # TODO: save the onnx_model to settings.onnx_classifier_path
    with open(settings.onnx_classifier_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
