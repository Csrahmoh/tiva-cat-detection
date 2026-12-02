import argparse
import csv
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Run the YOLOv8 and Tiva C cat detection experiment.")
parser.add_argument("mode", choices=("camera", "test", "results"))
parser.add_argument("--port", help="Serial port, such as COM5")
parser.add_argument("--baud", type=int, choices=(9600, 115200), default=115200)
parser.add_argument("--dataset", type=Path, default=ROOT / "test_set" / "raw-img")
parser.add_argument("--log", type=Path, default=ROOT / "results" / "exp_log.csv")
parser.add_argument("--no-show", action="store_true", help="Save charts without displaying a window")
args = parser.parse_args()

MODE = args.mode
BAUD = args.baud
CONF = 0.5
DATASET = args.dataset
LOG = args.log

if MODE in ("camera", "test"):
    if not args.port:
        parser.error("--port is required for camera and test modes")
    import cv2
    import numpy as np
    import serial
    from ultralytics import YOLO

if MODE in ("test", "results"):
    import matplotlib.pyplot as plt

MODELS = ["yolov8n.pt", "yolov8s.pt"]

ANIMALS = [
    "gatto", "cane", "cavallo", "elefante",
    "farfalla", "gallina", "mucca",
    "pecora", "ragno", "scoiattolo"
]

HEADERS = [
    "mode", "image", "truth", "model", "conf", "baud",
    "decision", "command", "inference_ms",
    "serial_rtt_ms", "total_ms", "correct"
]

if MODE in ("camera", "test"):
    LOG.parent.mkdir(parents=True, exist_ok=True)


# Detect cat and communicate with Tiva C
def detect_and_send(frame, model, ser):

    start = time.perf_counter()

    result = model(frame, conf=CONF, verbose=False)[0]
    cat = any(int(b.cls) == 15 for b in result.boxes)

    after_model = time.perf_counter()

    command = b"C" if cat else b"N"
    ser.write(command)

    if ser.read(1) != b"K":
        raise RuntimeError("No ACK from Tiva C")

    end = time.perf_counter()

    return (
        result, cat, command.decode(),
        (after_model - start) * 1000,
        (end - after_model) * 1000,
        (end - start) * 1000
    )


# Read already completed images to avoid duplicates
completed = set()

if os.path.exists(LOG):
    with open(LOG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "test":
                completed.add((
                    row["model"],
                    row["baud"],
                    row["image"]
                ))


# Run tests or camera
if MODE in ("test", "camera"):

    if MODE == "test" and not os.path.isdir(DATASET):
        raise FileNotFoundError("Check DATASET path")

    new_file = (
        not os.path.exists(LOG)
        or os.path.getsize(LOG) == 0
    )

    # Always APPEND. Never delete old results.
    with serial.Serial(args.port, BAUD, timeout=2) as ser, \
         open(LOG, "a", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow(HEADERS)

        models_to_run = (
            MODELS if MODE == "test" else ["yolov8n.pt"]
        )

        for model_name in models_to_run:

            model = YOLO(model_name)

            if MODE == "camera":

                cap = cv2.VideoCapture(0)

                if not cap.isOpened():
                    raise RuntimeError("Cannot open camera")

                try:
                    while True:

                        ok, frame = cap.read()
                        if not ok:
                            break

                        result, cat, command, inf, serial_ms, total = \
                            detect_and_send(frame, model, ser)

                        writer.writerow([
                            "camera", "live", "", model_name,
                            CONF, BAUD,
                            "cat" if cat else "no_cat",
                            command,
                            round(inf, 2),
                            round(serial_ms, 2),
                            round(total, 2), ""
                        ])

                        cv2.imshow("Camera", result.plot())

                        if cv2.waitKey(1) == 27:
                            break

                finally:
                    cap.release()
                    cv2.destroyAllWindows()

            elif MODE == "test":

                count = 0
                warmed_up = False

                for animal in ANIMALS:

                    folder = os.path.join(DATASET, animal)

                    if not os.path.isdir(folder):
                        print("Missing folder:", folder)
                        continue

                    truth = "cat" if animal == "gatto" else "no_cat"

                    for name in sorted(os.listdir(folder)):

                        if not name.lower().endswith(
                            (".jpg", ".jpeg", ".png", ".webp")
                        ):
                            continue

                        image_name = animal + "/" + name

                        key = (model_name, str(BAUD), image_name)

                        # Do not repeat an already saved test
                        if key in completed:
                            continue

                        image_bytes = np.fromfile(Path(folder) / name, dtype=np.uint8)
                        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR) if image_bytes.size else None

                        if frame is None:
                            print("Cannot read:", image_name)
                            continue

                        if not warmed_up:
                            model(frame, conf=CONF, verbose=False)
                            warmed_up = True

                        result, cat, command, inf, serial_ms, total = \
                            detect_and_send(frame, model, ser)

                        decision = "cat" if cat else "no_cat"
                        correct = int(decision == truth)

                        writer.writerow([
                            "test", image_name, truth,
                            model_name, CONF, BAUD,
                            decision, command,
                            round(inf, 2),
                            round(serial_ms, 2),
                            round(total, 2),
                            correct
                        ])

                        completed.add(key)
                        count += 1

                        if count % 100 == 0:
                            print(
                                model_name,
                                "Baud:", BAUD,
                                "Processed:", count,
                                flush=True
                            )

                print(
                    model_name,
                    "New images:", count,
                    "Baud:", BAUD
                )


# Read and display ALL saved experiments
if MODE in ("test", "results"):

    stats = {}

    with open(LOG, newline="", encoding="utf-8") as f:

        seen = set()

        for row in csv.DictReader(f):

            if row["mode"] != "test":
                continue

            model = row["model"]
            baud = row["baud"]
            image_name = row["image"]

            # Ignore duplicate saved records
            record_key = (model, baud, image_name)

            if record_key in seen:
                continue

            seen.add(record_key)

            key = (model, int(baud))

            if key not in stats:
                stats[key] = {
                    "TP": 0, "FP": 0,
                    "FN": 0, "TN": 0,
                    "inference": 0,
                    "serial": 0,
                    "total": 0,
                    "count": 0,
                    "images": set()
                }

            s = stats[key]
            s["count"] += 1
            s["images"].add(image_name)

            truth = row["truth"]
            decision = row["decision"]

            if truth == "cat" and decision == "cat":
                s["TP"] += 1
            elif truth == "no_cat" and decision == "cat":
                s["FP"] += 1
            elif truth == "cat" and decision == "no_cat":
                s["FN"] += 1
            elif truth == "no_cat" and decision == "no_cat":
                s["TN"] += 1

            s["inference"] += float(row["inference_ms"])
            s["serial"] += float(row["serial_rtt_ms"])
            s["total"] += float(row["total_ms"])


    results = {}

    print("\n========== FINAL RESULTS ==========")

    keys = sorted(stats, key=lambda k: (k[1], k[0]))

    for key in keys:

        model, baud = key
        s = stats[key]

        n = s["count"]
        tp = s["TP"]
        fp = s["FP"]
        fn = s["FN"]
        tn = s["TN"]

        accuracy = 100 * (tp + tn) / n
        precision = 100 * tp / (tp + fp) if tp + fp else 0
        recall = 100 * tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        results[key] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Inference": s["inference"] / n,
            "Serial RTT": s["serial"] / n,
            "Total Latency": s["total"] / n
        }

        print("\n------------------------------")
        print("Model:", model)
        print("Baud:", baud)
        print("Images:", n)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Precision:", round(precision, 2), "%")
        print("Recall:", round(recall, 2), "%")
        print("F1:", round(f1, 2), "%")
        print("TP:", tp, "FP:", fp, "FN:", fn, "TN:", tn)
        print("Inference:", round(s["inference"] / n, 2), "ms")
        print("Serial RTT:", round(s["serial"] / n, 2), "ms")
        print("Total Latency:", round(s["total"] / n, 2), "ms")

    if not results:
        raise RuntimeError("No saved test results found")

    if len(stats) > 1:
        image_sets = [stats[k]["images"] for k in keys]
        if all(x == image_sets[0] for x in image_sets):
            print("\nAll experiments used the same images.")
        else:
            print("\nWARNING: Image sets are not identical.")


    # Charts for ALL saved Baud Rates and Models
    labels = [
        model.replace(".pt", "") + "\n" + str(baud)
        for model, baud in keys
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    fig.suptitle(
        "YOLOv8 + Tiva C Performance Comparison",
        fontsize=16
    )

    # Accuracy metrics
    metrics = ["Accuracy", "Precision", "Recall", "F1"]

    for i, metric in enumerate(metrics):
        positions = [
            j + (i - 1.5) * 0.2
            for j in range(len(keys))
        ]

        axes[0, 0].bar(
            positions,
            [results[k][metric] for k in keys],
            0.2,
            label=metric
        )

    axes[0, 0].set_xticks(range(len(keys)), labels)
    axes[0, 0].set_ylim(0, 110)
    axes[0, 0].set_title("Software: Accuracy Metrics")
    axes[0, 0].set_ylabel("Percentage (%)")
    axes[0, 0].legend()

    # Inference
    axes[0, 1].bar(
        labels,
        [results[k]["Inference"] for k in keys]
    )
    axes[0, 1].set_title("Software: Inference Time")
    axes[0, 1].set_ylabel("Milliseconds (ms)")

    # UART
    axes[1, 0].bar(
        labels,
        [results[k]["Serial RTT"] for k in keys]
    )
    axes[1, 0].set_title("Hardware: UART Serial RTT")
    axes[1, 0].set_ylabel("Milliseconds (ms)")

    # Total Latency
    axes[1, 1].bar(
        labels,
        [results[k]["Total Latency"] for k in keys]
    )
    axes[1, 1].set_title("Total System Latency")
    axes[1, 1].set_ylabel("Milliseconds (ms)")

    plt.tight_layout()

    CHART = LOG.with_name(LOG.stem + "_comparison.png")

    plt.savefig(CHART, dpi=300)
    print("\nChart saved:", CHART)

    if not args.no_show:
        plt.show()
    plt.close(fig)
