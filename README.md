# Cat Detection with YOLOv8 and Tiva C

This embedded-systems experiment detects cats in images or webcam frames on a PC and sends the binary decision over UART to a Tiva C LaunchPad. The board switches its green LED and acknowledges the command. The host compares YOLOv8n and YOLOv8s at 9,600 and 115,200 baud using classification metrics and timing measurements.

## Project layout

- [Firmware](firmware/) contains the Keil µVision project and C source for the TM4C123GH6PM.
- [Host](host/run_experiment.py) contains the webcam, image evaluation, and results modes.
- [Test images](test_set/raw-img/) contains 26,179 images across ten classes (about 614 MB). The original folder names are preserved. `gatto` is the positive class and the other nine folders are negatives.
- [Recorded measurements](results/recorded.csv) contains the original experiment log. The four recorded model and baud-rate combinations each cover 26,179 distinct images. Use a fresh log to collect new measurements.

## Setup

1. Open `firmware/Cat_Tiva.uvprojx` in Keil µVision 5 with Arm Compiler 6. Install the Keil TM4C device pack and Arm CMSIS pack if µVision prompts for them.
2. Set `BAUD` in `firmware/main.c` to 9600 or 115200. Build and flash the project, then locate the board's virtual COM port. The host must use the same baud rate. UART0 uses PA0 (RX) and PA1 (TX), configured for 8N1. The green LED is PF3.
3. From the project root, create a Python 3.12 environment and install the pinned direct dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

On Windows PowerShell, replace `python` in the examples with `.\.venv\Scripts\python`, or activate the environment first. The first inference run may download the Ultralytics model weights.

## Run the experiment

Replace `COM5` with your board's port.

```powershell
# Live webcam demo with YOLOv8n. Press Esc to exit.
python host/run_experiment.py camera --port COM5 --baud 115200

# Run both models on the bundled dataset.
python host/run_experiment.py test --port COM5 --baud 115200 --no-show

# Reflash the firmware at 9600 baud, then run the second configuration.
python host/run_experiment.py test --port COM5 --baud 9600 --no-show

# Plot the bundled historical measurements. No board or model download is needed.
python host/run_experiment.py results --log results/recorded.csv --no-show
```

New measurements append to `results/exp_log.csv`. Test mode skips previously logged combinations of model, baud rate, and relative image path. Use `--log` with a new filename for an independent run or when switching datasets with `--dataset`. Results mode saves a comparison PNG beside the selected CSV.

## UART and measurements

- `C` turns the LED on when YOLO reports a cat at confidence 0.50 or higher. `N` turns it off. The firmware returns `K` after applying either command.
- **Inference** covers the host model call and cat decision. **UART round-trip time** covers the host write through receipt of `K`, including serial stack and firmware processing. **Total latency** covers those two intervals and excludes image loading, rendering, and CSV output.
- Results are grouped by model and baud rate. The script reports accuracy, precision, recall, F1, and the confusion-matrix counts. It flags comparisons where configurations were evaluated on different image sets.

## Recorded results

YOLOv8n achieved 76.24% F1 and YOLOv8s achieved 85.53% F1 at both baud rates. Across both models, mean UART round-trip time was 5.73–5.74 ms at 9,600 baud and 0.83–0.88 ms at 115,200 baud. The two sets of runs also had different host inference times, so compare the UART interval directly when evaluating the serial link.

## Test images

The image collection is supplied with the experiment. The supplied files do not establish the original image sources or redistribution terms. Confirm those terms before making the dataset public.
