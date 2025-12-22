from sentence_transformers import SentenceTransformer
from src.scripts.settings import Settings
import boto3
import joblib
import zipfile


def download_models(settings: Settings):
    s3 = boto3.client("s3")

    settings.ST_PATH.parent.mkdir(parents=True, exist_ok=True)

    s3.download_file(
        settings.BUCKET_NAME, settings.CLASSIFIER_KEY, str(settings.CLASSIFIER_PATH)
    )
    s3.download_file(
        settings.BUCKET_NAME, settings.ST_ZIP_KEY, str(settings.ST_ZIP_PATH)
    )

    with zipfile.ZipFile(settings.ST_ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(settings.ST_PATH.parent)

    settings.ST_ZIP_PATH.unlink()


def load_models(settings: Settings) -> tuple[object, SentenceTransformer]:
    return (
        joblib.load(settings.CLASSIFIER_PATH),
        SentenceTransformer(str(settings.ST_PATH)),
    )
