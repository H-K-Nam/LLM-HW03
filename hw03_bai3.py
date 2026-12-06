import os
import re
import sys
import tarfile
import time
import urllib.request
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def ensure_imdb_dataset(base_dir="aclImdb", tar_path="aclImdb_v1.tar.gz"):
    if os.path.exists(os.path.join(base_dir, "train")) and os.path.exists(os.path.join(base_dir, "test")):
        return
    if not os.path.exists(tar_path):
        print(f"Đang tải bộ dữ liệu IMDB từ {IMDB_URL} ...")
        urllib.request.urlretrieve(IMDB_URL, tar_path)
    print("Đang giải nén bộ dữ liệu IMDB...")
    with tarfile.open(tar_path, "r:gz") as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(filter="data")
        else:
            tar.extractall()
    print("Hoàn tất chuẩn bị dữ liệu.")


def load_imdb_split(split_dir):
    texts, labels = [], []
    for label_name, label_val in [("pos", 1), ("neg", 0)]:
        folder = os.path.join(split_dir, label_name)
        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".txt"):
                file_path = os.path.join(folder, filename)
                with open(file_path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
                    labels.append(label_val)
    return texts, labels


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).lower().strip()
    return text


def main():
    base_dir = "aclImdb"
    ensure_imdb_dataset(base_dir=base_dir)
    print("Đang nạp dữ liệu IMDB...")
    X_train, y_train = load_imdb_split(os.path.join(base_dir, "train"))
    X_test, y_test = load_imdb_split(os.path.join(base_dir, "test"))
    print(f"Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu\n")

    vectorizers = {
        "BoW (CountVectorizer)": CountVectorizer(
            stop_words="english",
            preprocessor=clean_text,
        ),
        "TF-IDF (TfidfVectorizer)": TfidfVectorizer(
            stop_words="english",
            preprocessor=clean_text,
        ),
        "TF-IDF + n-gram (1, 2)": TfidfVectorizer(
            stop_words="english",
            preprocessor=clean_text,
            ngram_range=(1, 2),
        ),
    }

    print(f"{'Đặc trưng':<28} | {'Số chiều':<10} | {'Accuracy':<10} | {'Macro-F1':<10} | {'Thời gian (s)':<12}")
    print("-" * 80)

    for name, vec in vectorizers.items():
        t0 = time.time()
        X_train_vec = vec.fit_transform(X_train)
        X_test_vec = vec.transform(X_test)

        clf = LinearSVC(random_state=42)
        clf.fit(X_train_vec, y_train)

        y_pred = clf.predict(X_test_vec)
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        elapsed = time.time() - t0

        print(f"{name:<28} | {X_train_vec.shape[1]:<10} | {acc:.4f}     | {macro_f1:.4f}     | {elapsed:.2f}")


if __name__ == "__main__":
    main()
