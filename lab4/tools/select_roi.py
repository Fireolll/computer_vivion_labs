import cv2
import json
import argparse


def select_polygon(image_path, window="ROI"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    clone = img.copy()
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and len(points) > 0:
            points.pop()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    print("[" + window + "] ЛКМ — точка, ПКМ — видалити, Enter — готово, q — вихід")

    while True:
        tmp = clone.copy()
        for i, p in enumerate(points):
            cv2.circle(tmp, p, 4, (0, 0, 255), -1)
            if i > 0:
                cv2.line(tmp, points[i - 1], p, (0, 255, 0), 2)
        cv2.imshow(window, tmp)
        key = cv2.waitKey(20) & 0xFF
        if key == 13:
            break
        if key == ord("q"):
            points = []
            break

    cv2.destroyAllWindows()
    return points if len(points) >= 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landsat", default="data/landsat.png")
    ap.add_argument("--bing", default="data/bing.png")
    ap.add_argument("--out", default="data/roi.json")
    args = ap.parse_args()

    print("Крок 1: полігон на Landsat")
    poly1 = select_polygon(args.landsat, "Landsat ROI")
    print("Крок 2: полігон на Bing")
    poly2 = select_polygon(args.bing, "Bing ROI")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"img1": poly1, "img2": poly2}, f)
    print("[OK] ROI збережено: " + args.out)


if __name__ == "__main__":
    main()
