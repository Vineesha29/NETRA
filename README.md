# NETRA

Night-time Enabled Thermal Recognition for Autonomous Surveillance

Surveillance cameras are great until the sun goes down. Or until fog rolls in. Or smoke. That's exactly when most systems go blind — and exactly when you need them the most.

NETRA is our attempt to fix that. It's a thermal-based autonomous surveillance system built to detect people and vehicles from drones in real time, even in complete darkness or through obscurants like fog and smoke. The name stands for *Night-time Enabled Thermal Recognition for Autonomous Surveillance*, but really, it just means a pair of eyes that don't need light.

We built this as our final year project at MVSR Engineering College. It started as a simulation-based prototype, but we pushed it all the way to deployment on a Raspberry Pi 4. It runs locally, without the cloud, and it actually works.

## Why we built it

Traditional RGB cameras fail in low light and bad weather. Thermal cameras solve the visibility problem, but bring their own headaches — low contrast, sensor noise, blurry edges, and tiny targets. When you're flying at 60 to 130 metres, a person takes up less than 5% of the image. Most object detectors just shrug at that scale.

We wanted a system that could:

- Reliably spot humans and vehicles in thermal footage
- Filter out false alarms caused by thermal flicker
- Adapt its behaviour depending on the mission
- Run on cheap, power-efficient hardware without relying on the internet

So we took YOLOv8n-p2, added a preprocessing pipeline, threw in temporal filtering, and mixed real data with synthetic data from AirSim to help it generalise better. The result is NETRA.

## What it does

When a thermal frame goes into NETRA, here's what happens under the hood:

#### 1. Preprocessing

The frame goes through a median filter to kill salt-and-pepper noise, followed by CLAHE to boost local contrast. It doesn't sound like much, but it makes a huge difference for thermal signatures.

#### 2. Detection

The preprocessed frame hits the detection model — a YOLOv8n-p2 network. The P2 detection head is the secret sauce here: it operates at a higher spatial resolution than standard YOLO heads, so it can actually see those tiny, pixel-sized targets that usually get lost during downsampling.

#### 3. Temporal filtering

Thermal noise can cause a single-frame false positive, but it rarely persists across multiple frames. We maintain a rolling buffer of five frames and only confirm a detection if it shows up in at least three of them — a 3/5 rule that cuts down false alarms dramatically without sacrificing recall.

#### 4. Operational modes

NETRA switches behaviour depending on the mission:

| Mode         | Behaviour                                                                            |
| Surveillance | Lower resolution, frame-skipping — saves power during routine patrols                |
| SAR          | Lower confidence threshold, higher inference frequency — minimises missed detections |
| Confirmation | Full resolution, every frame — double-checks uncertain detections                    |

#### 5. Georeferencing

Any confirmed detection gets georeferenced using the drone's altitude, GPS, and camera field of view to estimate the real-world position of the target. It's not centimetre-perfect, but it's good enough to tell a ground team where to look.

## How we built it

The training was done on a machine with an external GPU, but the deployment target is strictly edge hardware. We exported the model to OpenVINO with INT8 quantisation, scaled down the input resolution, and added adaptive frame-skipping. On a Raspberry Pi 4, this gets us 5–8 FPS on CPU alone — enough for practical surveillance work.

The simulation side runs on AirSim (Africa-W environment) with custom waypoint navigation and a GUI for watching detections live instead of digging through logs.

## Results

We tested NETRA extensively on the HIT-UAV thermal dataset, and validated it on raw, unprocessed images to check real-world robustness.

#### Detection performance (HIT-UAV)

| Metric  | Raw images | Preprocessed |
|---------|-----------:|--------------:|
| mAP@50  |      0.884 |         0.903 |
| Recall  |          — |         0.870 |

That small drop between raw and preprocessed performance tells us the model is genuinely robust, not just overfitted to the preprocessing pipeline.

#### Effect of preprocessing + synthetic fine-tuning

| Metric    | Before | After |
|-----------|-------:|------:|
| Precision |   0.92 | 0.965 |
| Recall    |   0.76 |  0.92 |
| mAP@50    |   0.89 |  0.96 |
| mAP@50-95 |   0.58 |  0.71 |

The biggest leap was in recall — better contrast and more varied training data helped the model stop overlooking faint thermal signatures.

#### Cross-dataset evaluation (MONET)

| Terrain          | mAP@50 |
|------------------|-------:|
| Open terrain     |  0.387 |
| Dense vegetation |  0.171 |

This tells us the model generalises to some extent, but domain shift is still a real problem when moving from campus-style environments to forests. More diverse training data is the obvious fix.

## Getting it running

Clone the repo:

```bash
git clone https://github.com/Vineesha29/NETRA.git
cd NETRA
```

Dependencies: Python 3.10, PyTorch, OpenCV, Ultralytics YOLOv8, and AirSim if you want the simulation environment. There isn't a single `requirements.txt` checked in yet — the imports in the scripts will tell you what's missing.

Datasets: Download the HIT-UAV dataset and the BIRDSAI dataset. The BIRDSAI downloader script in the repo fetches files from Azure blob storage.

Train the model from scratch:

```bash
python scripts/train.py --data hit_uav.yaml --model yolov8n-p2.pt --epochs 100
```

Run the demo in simulation:

```bash
python scripts/netra_demo.py --weights /path/to/best.pt --mode surveillance
```

For Raspberry Pi deployment, export the model to OpenVINO INT8 and copy it over — the inference script handles resolution scaling and frame-skipping automatically based on the selected mode.

> We used RealVNC Viewer to remotely access the Pi during testing. Not strictly required, but it makes life easier when the drone is on the other side of the field.

## What's next

This is a solid prototype, but it's not production-ready yet. With another semester, here's what we'd tackle:

1. Real-world drone integration — everything currently runs in AirSim. Putting this on an actual UAV with a thermal camera means dealing with real vibrations, weather, and lighting.
2. Proper tracking — adding ByteTrack or DeepSORT for persistent target IDs across frames.
3. More classes — beyond humans and vehicles, into wildlife monitoring, disaster response, and border security.
4. Better georeferencing — fusing IMU, GPS, and camera calibration data for coordinates accurate enough to dispatch rangers or rescue teams.
5. Real-time alerts — SMS, push notifications, or a simple operator dashboard.
6. A larger, more diverse dataset — the drop on MONET vegetation scenes shows the model hasn't seen enough varied terrain. More data from forests, mountains, and extreme weather would go a long way.

## Contributors

This was a team effort, and the work split naturally into three lanes.

Gangidi Vineesha — [@Vineesha29](https://github.com/Vineesha29)

System architecture, integration, and deployment. Made sure all the modules actually talked to each other, owned the move to the Raspberry Pi, and kept the pipeline from falling over under real hardware constraints.

Jammalamadaka Shiva Shreya — [@198reya](https://github.com/198reya)

Simulation and visualization. Set up the AirSim environment, wrote the waypoint navigation logic, and built the GUI that let the team watch detections happen live instead of digging through logs.

Onteddu Pooja — [@poojitareddy](https://github.com/poojitareddy)

Model and data. Handled dataset preprocessing, fine-tuned YOLOv8n-p2 on HIT-UAV, blended in synthetic AirSim data, and built the temporal filtering logic that keeps the detections trustworthy.

We were guided by Mr. Y Sathish, Assistant Professor, Department of CSE (Allied), MVSREC. His feedback kept us from going too far down the wrong rabbit holes.

## Acknowledgments

- The HIT-UAV team, for releasing their thermal dataset
- The BIRDSAI project, for conservation-focused data that helped us think beyond security applications
- AirSim and Unreal Engine, for a sandbox to test in without crashing expensive drones
- Ultralytics, for making YOLOv8 accessible enough that we could focus on the application instead of reinventing the wheel

## License

MIT. Use it, modify it, build on it — just don't forget to credit the original authors.

*NETRA is a proof of concept. It hasn't been certified for operational deployment, and we don't recommend using it in live scenarios without thorough testing and regulatory clearance. But as a research prototype, we're proud of what it can do.*
