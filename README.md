This project detects cars, vans, and trucks parked on red curbs in 4K drone images using YOLOv8 and SAHI.

![Annotated detection result: green boxes for legal vehicles, a red box for a vehicle on a red curb, and a red overlay on the detected curb](assets/final_result.png)

The annotated image above is the committed sample output. Green boxes mark legal vehicles, the red box marks a vehicle whose bounding box overlaps a red curb, and the red overlay marks the detected curb zone. The legend in that image reports 25 legal vehicles, 1 red curb zone, and 1 illegal parking violation.

The raw drone images used here are of the NTNU campus. They were provided by the course lecturer for this academic project.

## How detection works

`yolov8_detection.py` loads `mshamrai/yolov8x-visdrone` from Hugging Face and runs SAHI sliced inference on 512×512 tiles with 25% overlap. Detections smaller than 50 pixels², and any class other than `car`, `van`, or `truck`, are dropped. The confidence threshold is 0.30.

Red curbs are found by `red_line_detector.py`. If `runs/segment/runs/segment/red_line_seg/weights/best.pt` is present, a YOLOv8 segmentation model runs at confidence 0.05. If that file is missing, or if the model returns no masks, the detector falls back to HSV red-color thresholding, morphological cleanup, and a 100-pixel contour-area filter.

The red mask is dilated by 2 pixels. A kept vehicle is flagged illegal when at least 8% of its bounding-box pixels fall inside that dilated mask.

## Setup

```bash
python -m venv UAV_VENV
source UAV_VENV/bin/activate
pip install ultralytics sahi opencv-python torch torchvision huggingface_hub numpy pyproj folium
```

`pyproj` is required by `convert_pixel_to_gps.py` and `collinearity_math.py`. `folium` is required by `visualize_map.py`. CUDA is used when `torch.cuda.is_available()` is true; otherwise the detector runs on CPU.

Place input `.jpg` / `.JPG` files in the working directory or pass their paths on the command line. Those image files are gitignored.

## Single-image detection

```bash
python yolov8_detection.py <image_name>.jpg
```

If no path is given, the script looks for `0031549.jpg`.

Outputs:

- `output/final_result.png`: annotated image with legal and illegal vehicles, the red-curb overlay, and a count legend
- `output/metashape_markers.csv`: center-pixel coordinates of illegal vehicles (`marker_label,image_name,x_pixel,y_pixel`)

## Batch, GPS, and map scripts

These scripts, and the HSV fallback when segmentation weights are absent, were added by `ntustigl`. The work was merged from [pull request #1](https://github.com/SametAtas/uav-illegal-parking-taipei/pull/1), opened from the GitHub account `jinguanchiou`.

### `batch_detect.py`

Runs the same detection and violation rule over every `.jpg` and `.JPG` in a directory. The model is loaded once.

```bash
python batch_detect.py <image_dir> [output_dir]
```

Defaults: `image_dir` is `D:\UAV\C`, `output_dir` is `./output/batch`.

Outputs in the output directory:

- `<stem>_result.png` and `<stem>_detections.json` for each image
- `all_illegal_markers.csv`: illegal-vehicle centers (`marker_label,image_name,class,confidence,x_pixel,y_pixel`)
- `summary.csv`: per-image vehicle, red-zone, legal, illegal, and timing counts
- `all_detections.json`: run config, totals, and per-image detections

### `convert_pixel_to_gps.py`

Reads the batch marker CSV, pulls DJI XMP tags from each source image (GPS, relative altitude, gimbal roll/pitch/yaw), and back-projects each illegal-vehicle center onto a flat ground plane with the collinearity equations in the script. Camera intrinsics default to `f=2873.64`, `cx=15.89`, `cy=-6.54`, image size 4000×3000, matching `collinearity_math.py`. Images missing any required DJI tag are skipped.

Detections of the same class whose TWD97 positions are within 10 m are merged into one cluster. The CLI keeps clusters with at least one sighting.

```bash
python convert_pixel_to_gps.py [markers.csv] [image_dir] [out.csv]
```

Defaults: `./output/batch/all_illegal_markers.csv`, `D:\UAV\C`, `./output/batch/illegal_vehicles_gps.csv`.

The output CSV has `marker_label`, `class`, WGS84 `latitude`/`longitude`, `twd97_x`/`twd97_y`, `num_sightings`, and `source_images`.

This path uses EXIF pose and a constant altitude. It does not read a depth map.

### `visualize_map.py`

Builds a Folium HTML map from the GPS CSV and the DJI EXIF of `.JPG` files in the image directory. The map shows an OpenStreetMap layer, an Esri satellite layer, the drone flight path, and one marker per unique vehicle, grouped by sighting count (1, 2, or 3 or more).

```bash
python visualize_map.py [vehicles.csv] [image_dir] [out.html]
```

Defaults: `./output/batch_v2/illegal_vehicles_gps.csv`, `D:\UAV\C`, `./output/batch_v2/map.html`. Those CSV and HTML defaults differ from the `./output/batch` paths used by the GPS script, so pass matching paths when you run the three scripts in sequence.

## Other scripts

| Script | Role |
| --- | --- |
| `red_line_detector.py` | Red-curb segmentation, HSV fallback, and bounding-box overlap |
| `train_red_line_seg.py` | Trains YOLOv8n-seg on `red_line_dataset/` with `project=runs/segment` and `name=red_line_seg` |
| `train_yolo.py` | Trains a detector on the CARPK dataset at `CARPK-1/extracted/CarPK/CarPK/CarPK.yaml` |
| `download_carpk.py` | Downloads the CARPK dataset from Roboflow |
| `fix_labels.py` | Rewrites CARPK label class indices to `0` |
| `get_exif.py` | Prints DJI XMP tags from a hardcoded image path |
| `collinearity_math.py` | Worked collinearity examples with hardcoded pixels and TWD97 coordinates |

The detection entry points use the VisDrone weights above. They do not load a CARPK-trained checkpoint.

## Citations

1. Ultralytics YOLOv8: Jocher, G., Chaurasia, A., and Qiu, J. (2023). *YOLO by Ultralytics*. https://github.com/ultralytics/ultralytics
2. SAHI: Akyon, F. C., Altinuc, S. O., and Temizel, A. (2022). Slicing aided hyper inference and fine-tuning for small object detection. *IEEE International Conference on Image Processing (ICIP)*. https://github.com/obss/sahi
3. VisDrone: Zhu, P., Wen, L., Du, D., et al. (2021). Detection and tracking meet drones challenge. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.
4. VisDrone YOLOv8x weights: Hugging Face repository `mshamrai/yolov8x-visdrone`.
