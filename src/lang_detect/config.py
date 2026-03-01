from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
CANDIDATES_DIR = MODELS_DIR / "candidates"
TRANSFORMER_DIR = MODELS_DIR / "transformer"

ENGLISH_WORDS_PATH = DATA_RAW_DIR / "english_words.txt"
NON_ENGLISH_WORDS_PATH = DATA_RAW_DIR / "non_english_words.txt"
DATASET_PATH = DATA_PROCESSED_DIR / "words.csv"
MODEL_PATH = MODELS_DIR / "model.joblib"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"

FASTTEXT_TRAIN_PATH = DATA_PROCESSED_DIR / "fasttext_train.txt"
FASTTEXT_VALID_PATH = DATA_PROCESSED_DIR / "fasttext_valid.txt"
FASTTEXT_MODEL_PATH = MODELS_DIR / "fasttext_model.bin"
HARD_NEGATIVES_NON_ENGLISH_PATH = DATA_RAW_DIR / "hard_negatives_non_english.txt"
TRANSFORMER_MODEL_ONNX_PATH = TRANSFORMER_DIR / "model.onnx"
TRANSFORMER_MODEL_INT8_ONNX_PATH = TRANSFORMER_DIR / "model.int8.onnx"
TRANSFORMER_CALIBRATION_PATH = TRANSFORMER_DIR / "calibration.json"
TRANSFORMER_CHECKPOINT_DIR = TRANSFORMER_DIR / "checkpoint_best"

BENCHMARK_PATH = DATA_PROCESSED_DIR / "benchmark.csv"
BENCHMARK_MANIFEST_PATH = DATA_PROCESSED_DIR / "benchmark_manifest.json"
LIVE_WORD_BUFFER_PATH = DATA_PROCESSED_DIR / "live_word_buffer.json"
CHAMPION_MANIFEST_PATH = REGISTRY_DIR / "champion_manifest.json"
