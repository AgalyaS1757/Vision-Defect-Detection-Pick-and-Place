# Vision-Based Defect Detection and Accept/Reject Decision System for Robotic Pick-and-Place Inspection

A machine-vision pipeline that detects and localizes defects in product images and feeds a simulated robot controller that decides whether to **accept**, **reject**, or send a part for **manual review**.

## Motivation

Japan's manufacturers (for example Keyence, Omron and FANUC) combine machine vision with robot automation to meet strict zero-defect quality standards while facing a shrinking labor force. Manual inspection is slow and inconsistent, and real factories have very few defective samples to train on. This project explores how to detect defects using mostly defect-free images and how to turn model confidence into a practical robot decision.

## Objectives

1. Classify and localize defects in product images.
2. Compare a supervised CNN with unsupervised anomaly detection (PatchCore).
3. Simulate a robot accept / reject / review decision using confidence thresholds.
4. Evaluate in industrial terms: false accept rate, false reject rate and inference time per part.

## Dataset

- **MVTec AD** (https://www.mvtec.com/company/research/datasets/mvtec-ad), free for non-commercial research.
- Categories used: `screw`, `metal_nut`, `transistor`.
- PatchCore is trained on defect-free images only. The test set contains good and defective images with pixel-level masks.

## Pipeline

```
Image -> Preprocessing -> Model (CNN / PatchCore) -> Anomaly score + heatmap
      -> Decision logic (accept / review / reject) -> Log -> Dashboard
```

## Methods

| Component | Details |
|---|---|
| Supervised baseline | ResNet18 (ImageNet pretrained) fine-tuned for good vs. defective, 10 epochs, Adam, learning rate 1e-4, 224x224 input |
| Anomaly detection | PatchCore via `anomalib` (2.x), resnet18 backbone, layers 2 and 3, coreset sampling ratio 0.1 |
| Decision logic | Score >= reject threshold: REJECT; between thresholds: MANUAL_REVIEW; otherwise ACCEPT |
| Dashboard | TODO: Power BI or Tableau |

## Results

### Model comparison

| Category | CNN AUROC | PatchCore image AUROC | PatchCore pixel AUROC |
|---|---|---|---|
| screw | 0.982 | 0.955 | 0.992 |
| metal_nut | 0.994 | 0.995 | 0.983 |
| transistor | 0.967 | 0.984 | 0.970 |

**Important:** the two methods are not evaluated on identical data. The CNN is trained on 70% of the test images (including defective ones) and scored on the remaining 30%. PatchCore never sees a defective image during training and is scored on the full test set. The numbers show each approach's strength but are not a strictly like-for-like comparison. PatchCore's advantage is that it needs no labeled defects, which is the realistic factory setting.

### Robot decision simulation

Thresholds (reject, review) on the normalized anomaly score: strict (0.50, 0.30), balanced (0.70, 0.50), lenient (0.85, 0.65).

| Threshold setting | False accept rate | False reject rate | Review rate | Avg ms / part |
|---|---|---|---|---|
| Strict | TODO | TODO | TODO | TODO |
| Balanced | TODO | TODO | TODO | TODO |
| Lenient | TODO | TODO | TODO | TODO |

Note: inference time was measured on a CPU in Google Colab and includes data loading, so it overstates the time a dedicated GPU or edge device would need.

### Heatmap examples

TODO: add 2 to 3 heatmap overlays from `images/` (include one failure case).

### Dashboard

TODO: add dashboard screenshot at `images/dashboard.png`.

### Demo video

TODO: add link to a 2 to 3 minute demo of the simulated conveyor.

## Cost analysis (illustrative)

Assumed costs, not real factory data: missed defect = 100 units, wrongly rejected good part = 5 units, manual review = 1 unit. TODO: state which threshold setting gives the lowest total cost.

## Repository structure

```
notebooks/
  Defect_Detection_Colab.ipynb
results/
  dataset_summary.csv
  model_comparison.csv
  anomaly_scores.csv
  decisions.csv
  threshold_results.csv
images/
README.md
requirements.txt
```

## How to reproduce

1. Open `notebooks/Defect_Detection_Colab.ipynb` in Google Colab and set the runtime to **T4 GPU**.
2. Run the cells in order. The notebook downloads MVTec AD, trains both models, runs the simulation and exports the results.
3. Dependencies: `pip install anomalib opencv-python-headless scikit-learn pandas matplotlib`
4. `anomalib` APIs differ between versions. This project used the 2.x API.
5. Note: the PatchCore run in this repo was done on a CPU, which took several hours. A GPU is much faster.

## Limitations

- MVTec AD is a benchmark, not data from a live production line.
- The robot is simulated. There is no physical gripper, camera calibration or conveyor timing.
- Real lines have lighting changes, camera drift and new defect types that are not tested here.
- Only three of the fifteen MVTec categories were evaluated.
- Cost values are illustrative assumptions.
- CNN and PatchCore are scored on different data splits (see above).

## Future work

- Test on additional categories and a custom dataset captured with a phone or webcam.
- Add ROS 2 / Gazebo for a simulated robot arm.
- Export to ONNX and measure edge inference speed.

## References

- Bergmann et al., *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- `anomalib` library documentation.
- TODO: add Keyence, Omron and FANUC iRVision published material you cite.

## Author

Agalya | LinkedIn: linkedin.com/in/agalya-sathishkumar-900283245 | GitHub: github.com/AgalyaS1757
