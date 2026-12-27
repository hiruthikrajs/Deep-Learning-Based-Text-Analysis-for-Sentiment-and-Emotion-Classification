from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tensorflow.keras.preprocessing.sequence import pad_sequences
import mood_detection as md

root = Path(__file__).resolve().parent
groups = {
    "Happy": "admiration amusement excitement gratitude joy love optimism pride relief",
    "Sad": "sadness grief disappointment remorse",
    "Angry": "anger annoyance disgust",
    "Fear": "fear nervousness",
    "Neutral": "neutral",
}
names = (root / "data" / "emotions.txt").read_text(encoding="utf-8").split()
lookup = {names.index(n): mood for mood, words in groups.items() for n in words.split()}

def load_split(name):
    df = pd.read_csv(root / "data" / name, sep="\t", header=None,
                     names=["text", "labels", "id"], quoting=3, keep_default_na=False)
    texts, labels = [], []
    for text, raw in zip(df["text"], df["labels"]):
        mapped = {lookup.get(int(i)) for i in str(raw).split(",")}
        if len(mapped) == 1 and None not in mapped:
            texts.append(text.replace("\u2019", "'"))
            labels.append(mapped.pop())
    return texts, np.asarray(labels)

train_x, train_y = load_split("train.tsv")
dev_x, dev_y = load_split("dev.tsv")
test_x, test_y = load_split("test.tsv")
print("Samples:", len(train_x), len(dev_x), len(test_x), flush=True)
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=40000, sublinear_tf=True)),
])
print("Fitting text features and candidate...", flush=True)
x_train = features.fit_transform(train_x)
clf = LogisticRegression(C=2.0, max_iter=250, class_weight="balanced")
clf.fit(x_train, train_y)
classes = np.asarray(md.label_encoder.classes_)
assert list(clf.classes_) == list(classes), "Class order differs"

def probabilities(texts):
    seq = md.tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seq, maxlen=md.max_length, padding="post", truncating="post")
    base = md.model.predict(padded, batch_size=128, verbose=0)
    linear = clf.predict_proba(features.transform(texts))
    return base, linear

def metrics(y, probs):
    pred = classes[np.argmax(probs, axis=1)]
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}

print("Evaluating validation split...", flush=True)
dev_base, dev_linear = probabilities(dev_x)
baseline = metrics(dev_y, dev_base)
scores = {}
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    scores[alpha] = metrics(dev_y, (1-alpha)*dev_base + alpha*dev_linear)
    print("validation", alpha, scores[alpha], flush=True)
eligible = [a for a in scores if a > 0 and scores[a]["accuracy"] > baseline["accuracy"]
            and scores[a]["macro_f1"] > baseline["macro_f1"]]
chosen = max(eligible, key=lambda a: scores[a]["macro_f1"]) if eligible else 0.0
print("Selected candidate weight:", chosen, flush=True)
print("Evaluating held-out test split...", flush=True)
test_base, test_linear = probabilities(test_x)
base_test = metrics(test_y, test_base)
mixed = (1-chosen)*test_base + chosen*test_linear
proposed = metrics(test_y, mixed)
print("test baseline", base_test, "candidate", proposed, flush=True)
print("Baseline by class:\n", classification_report(test_y, classes[np.argmax(test_base, axis=1)], zero_division=0), flush=True)
print("Candidate by class:\n", classification_report(test_y, classes[np.argmax(mixed, axis=1)], zero_division=0), flush=True)
accepted = bool(chosen and proposed["accuracy"] > base_test["accuracy"]
                and proposed["macro_f1"] > base_test["macro_f1"])
result = {"validation": {str(k): v for k, v in scores.items()}, "weight": chosen,
          "test_baseline": base_test, "test_candidate": proposed, "accepted": accepted}
(root / "candidate_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
if accepted:
    joblib.dump({"features": features, "classifier": clf, "weight": chosen},
                root / "models" / "mood_linear_candidate.joblib")
print("Candidate accepted:", accepted, flush=True)
