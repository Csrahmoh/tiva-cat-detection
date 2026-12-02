# Cat Detection with YOLOv8 and Tiva C

This embedded-systems experiment detects cats in images or webcam frames on a PC and sends the binary decision over UART to a Tiva C LaunchPad. The board switches its green LED and acknowledges the command. The host compares YOLOv8n and YOLOv8s at 9,600 and 115,200 baud using classification metrics and timing measurements.

## Project layout

- [Firmware](firmware/) contains the Keil µVision project and C source for the TM4C123GH6PM.
- [Host](host/run_exp%20-%20for%20cat%20pic.py) contains the webcam, image evaluation, and results modes.
- [Test images](test_set/raw-img/) contains 26,179 Animals-10 images across ten classes (about 614 MB). The original folder names are preserved. `gatto` is the positive class and the other nine folders are negatives.
- [Recorded measurements](results/recorded.csv) contains the original experiment log. The four recorded model and baud-rate combinations each cover 26,179 distinct images. Use a fresh log to collect new measurements.

## Setup

1. Open `firmware/Cat_Tiva.uvprojx` in Keil µVision 5 with Arm Compiler 6. Install the Keil TM4C device pack and Arm CMSIS pack if µVision prompts for them.
2. Set `BAUD` in `firmware/main.c` to 9600 or 115200. Build and flash the project, then locate the board's virtual COM port. The host must use the same baud rate. UART0 uses PA0 (RX) and PA1 (TX), configured for 8N1. The green LED is PF3.
3. From the project root, create a Python 3.12 environment and install the pinned direct dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

The first inference run may download the Ultralytics model weights.

## Run the experiment

Set the options at the top of the Python script. Set `PORT` to the board's virtual serial port and match `BAUD` to the firmware (9600 or 115200).

- `MODE = "camera"` runs YOLOv8n on the webcam. Press Esc to exit.
- `MODE = "test"` evaluates both models on the bundled images and generates comparison charts. Reflash at the second baud rate, update `BAUD`, and repeat to compare both rates.
- `MODE = "results"` reads saved test measurements and creates charts without using the board. To reproduce the historical plots, change the `LOG` filename from `exp_log.csv` to `recorded.csv` before running this mode.

Run the script from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python "host/run_exp - for cat pic.py"
```

New measurements append to `results/exp_log.csv`. Test mode skips previously logged combinations of model, baud rate, and relative image path. Choose a new log filename for an independent run. The comparison chart is saved as `results/comparison_both_baud.png`.

## UART and measurements

- `C` turns the LED on when YOLO reports a cat at confidence 0.50 or higher. `N` turns it off. The firmware returns `K` after applying either command.
- **Inference** covers the host model call and cat decision. **UART round-trip time** covers the host write through receipt of `K`, including serial stack and firmware processing. **Total latency** covers those two intervals and excludes image loading, rendering, and CSV output.
- Results are grouped by model and baud rate. The script reports accuracy, precision, recall, F1, and the confusion-matrix counts. It flags comparisons where configurations were evaluated on different image sets.

## Recorded results

YOLOv8n achieved 76.24% F1 and YOLOv8s achieved 85.53% F1 at both baud rates. Across both models, mean UART round-trip time was 5.73–5.74 ms at 9,600 baud and 0.83–0.88 ms at 115,200 baud. The two sets of runs also had different host inference times, so compare the UART interval directly when evaluating the serial link.

## Dataset source

The test images come from **Animals-10**, published by **Alessio Corrado** on Kaggle. Kaggle lists the dataset under **GPL-2.0**. The copy used here retains the ten original class folder names and contains 1,668 cat images and 24,511 images from the other nine classes. [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)

## Project contributors

- Rahaf Almohammadi
- Rawan Alalawi
- Fatmah Aloufi
