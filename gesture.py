"""Hand gesture controller trained on your own data.
python gesture.py collect | train | run
"""
import csv, sys, time
import cv2, joblib, numpy as np, mediapipe as mp, pyautogui

LABELS = ["palm", "fist", "peace", "point", "ok", "rock"]
ACTIONS = {"palm": "space", "fist": "down", "peace": "up",
           "point": "right", "ok": "m", "rock": "f"}
DATA, MODEL = "data.csv", "model.joblib"

def features(hand):
    p = np.array([[l.x, l.y, l.z] for l in hand.landmark])
    p -= p[0]                                  # wrist is the origin
    p /= np.linalg.norm(p, axis=1).max()       # ignore hand size/distance
    return p.flatten()

def frames():
    cam = cv2.VideoCapture(0)
    with mp.solutions.hands.Hands(max_num_hands=1) as hands:
        while True:
            ok, img = cam.read()
            if not ok:
                sys.exit("Could not read the webcam")
            img = cv2.flip(img, 1)
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            hand = res.multi_hand_landmarks[0] if res.multi_hand_landmarks else None
            if hand:
                mp.solutions.drawing_utils.draw_landmarks(
                    img, hand, mp.solutions.hands.HAND_CONNECTIONS)
            yield img, hand

def show(img, text):
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("gesture", img)
    return cv2.waitKey(1) & 0xFF

def collect():
    todo = sys.argv[2:] or LABELS
    try:
        with open(DATA) as f:
            keep = [r for r in csv.reader(f) if r[0] not in todo]
    except FileNotFoundError:
        keep = []
    counts = {l: 0 for l in todo}
    i, start = 0, time.time()
    with open(DATA, "w", newline="") as f:
        out = csv.writer(f)
        out.writerows(keep)
        for img, hand in frames():
            label = todo[i]
            wait = 5 - (time.time() - start)
            if wait <= 0 and hand:
                out.writerow([label, *features(hand)])
                counts[label] += 1
            text = (f"Get ready: {label} {int(wait) + 1}" if wait > 0
                    else f"{label}: {counts[label]}/200")
            show(img, text)
            if counts[label] == 200:
                i, start = i + 1, time.time()
                if i == len(todo):
                    break

def train():
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import classification_report
    with open(DATA) as f:
        rows = list(csv.reader(f))
    train_rows, test_rows = [], []
    for label in LABELS:                        # test on the last 20% of each gesture
        r = [x for x in rows if x[0] == label]
        if not r:
            sys.exit(f"No samples for {label}, run collect again")
        cut = int(len(r) * 0.8)
        train_rows += r[:cut]
        test_rows += r[cut:]
    split = lambda rs: (np.array([x[1:] for x in rs], float), [x[0] for x in rs])
    X, y = split(train_rows)
    Xt, yt = split(test_rows)
    model = MLPClassifier((64, 32), max_iter=1000, random_state=0).fit(X, y)
    print(classification_report(yt, model.predict(Xt)))
    joblib.dump(model, MODEL)

def run():
    model = joblib.load(MODEL)
    last, streak = None, 0
    for img, hand in frames():
        label = "none"
        if hand:
            probs = model.predict_proba([features(hand)])[0]
            if probs.max() > 0.9:
                label = model.classes_[probs.argmax()]
        streak = streak + 1 if label == last else 1
        last = label
        if streak == 8 and label in ACTIONS:    # fire once per held gesture
            pyautogui.press(ACTIONS[label])
        if show(img, label) == ord("q"):
            break

if __name__ == "__main__":
    modes = {"collect": collect, "train": train, "run": run}
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]]()
