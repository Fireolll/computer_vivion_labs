import json
import os


def load_roi(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_roi(path, poly1, poly2):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"img1": poly1, "img2": poly2}, f, ensure_ascii=False, indent=2)
