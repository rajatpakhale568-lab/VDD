# VDD — Project Report Outline

## Abstract

VDD is an end-to-end vehicle damage assessment platform combining YOLOv8 damage localization, severity classification, hybrid INR repair costing and downloadable PDF reporting.

## Literature Review

Review object detection for damaged vehicles, transfer-learning classifiers, explainable AI and regional repair cost estimation. Cite the datasets and pre-trained model papers used in the implementation.

## Methodology

1. Dataset harmonization to six damage classes.
2. Stratified train/validation/test splitting and augmentation.
3. YOLOv8 detection and per-class evaluation.
4. Severity rules combined with EfficientNet-B0.
5. Synthetic cost data, rule engine, quantile LightGBM and SHAP.
6. FastAPI persistence, JWT authentication and PDF reporting.
7. Responsive Next.js user interface.

## Results

- Cost model test MAPE: 5.89% on the supplied synthetic validation data.
- Cost model test R2: 0.9861.
- Detection and severity metrics require execution on the final licensed datasets and trained checkpoints.

## Future Scope

Real garage quotation data, segmentation, plate OCR, fraud/duplicate detection, Hindi/English localization, feedback retraining and cloud object storage.
