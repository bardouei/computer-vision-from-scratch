# Road Defect Segmentation

Segment road defects in an image, video or live camera feed. The default selects `pothole` from a SegFormer checkpoint. Use `--label crack` to select the crack class. Coverage reports the fraction of image pixels assigned to the selected class. Perspective and field conditions affect that value, so it should be interpreted as an image statistic.

## Install

Run these commands inside `road-defect-segmentation`. Python 3.11 or 3.12 is recommended for PyTorch and OpenCV wheel availability.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```sh
python -m road_defect_segmentation --image /path/to/road.jpg --output outputs
python -m road_defect_segmentation --image /path/to/road.jpg --label crack --device cpu
python -m road_defect_segmentation --video /path/to/road.mp4 --output outputs/segmented.mp4 --no-display
python -m road_defect_segmentation --camera 0
```

Image mode writes `<stem>_overlay.png`, `<stem>_mask.png` and `<stem>_stats.json` under the output directory. The JSON contains `defect_pixels`, `coverage_percent` and the chosen `label`. The mask is aligned to the original image with values 0 and 255.

Before loading the model, the CLI checks the output directory and all three file paths. For example, a directory at `<stem>_mask.png` stops the command before any model download. The program checks the destinations again when saving the results.

When replacing image results, allow space for temporary copies of the previous files. If a file replacement fails, the program restores earlier files and removes new ones from that run. If recovery also fails, the error gives the location of the remaining backups. Wait for the command to finish before reading the three files together.

Video and webcam mode open a preview unless `--no-display` is set. Press **Q** or **Esc** to finish a preview. Pass an `.mp4` output path to record the overlay. The program refuses to use the input video or its aliases as output. It writes the recording to a temporary sibling file, publishing the result only after the writer closes. OpenCV writes the annotated video frames without the source audio track.

Use `--threshold` to select the minimum class probability, `--min-area` to remove small connected regions and `--alpha` to change overlay opacity. Device selection is `auto`, `cpu`, `mps` or `cuda`. Try `--device cpu` if the optional accelerator is unavailable.

## Model and offline operation

The default is [onebeans/segformer_crack_detection](https://huggingface.co/onebeans/segformer_crack_detection), pinned to commit `796c5caa4c68ed5333e375459f83258fa087f392`. The vendor lists an MIT license. Its configuration exposes `crack` and `potholes`. The first run fetches the model and processor and caches them with Hugging Face. The checkpoint is a demo dependency with no measured accuracy for the user's camera or road surface in this project. [Published checkpoint files](https://huggingface.co/onebeans/segformer_crack_detection/tree/796c5caa4c68ed5333e375459f83258fa087f392)

```sh
# Reuse a snapshot already in the Hugging Face cache
python -m road_defect_segmentation --image /path/to/road.jpg --local-files-only

# Use a separate local export
python -m road_defect_segmentation --model /path/to/segformer --local-files-only \
  --image /path/to/road.jpg --label pothole --device cpu
```

A custom repository or export needs SegFormer configuration, SafeTensors weights and an image-processor configuration. For repos that separate those files, pass `--model-subfolder` and `--processor-subfolder`. `--revision` can pin a custom Hub repo. The selected label comes from model metadata. The loader reports available labels when the name is missing or ambiguous.

## Code and tests

| File | Responsibility |
|---|---|
| `__main__.py` | CLI arguments and error reporting |
| `model.py` | Checkpoint loading, label validation and mask inference |
| `app.py` | File and camera handling, file publishing and pipeline orchestration |
| `geometry.py`, `overlay.py` | Connected components, mask statistics and rendering |

To run the tests in a fresh virtual environment, start in `road-defect-segmentation` and use the same dependencies as CI. The tests use a fixture model and run without PyTorch or a checkpoint download.

```sh
python -m pip install pytest numpy opencv-python
python -m pytest -q
```

For both tests and real inference, install the full project with `python -m pip install -e '.[dev]'` instead, then run the same pytest command.

The tests cover mask processing, model label resolution, input-alias protection, headless image and video output, and preserving existing output when inference fails. Network access is optional for the checks in [Testing](../TESTING.md).
