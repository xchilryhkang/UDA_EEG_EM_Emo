# xie2025-platotta: PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation of 3D Segmentation

- Authors: Jianxiang Xie, Yao Wu, Yachao Zhang, Xiaopei Zhang, Yuan Xie, Yanyun Qu. ACM MM 2025.
- Level B. Read: abstract only.
- Setting: multimodal TTA (camera + LiDAR), 3D semantic segmentation, teacher-student.

## Abstract-stated content
- Prototype-Guided Pseudo-Labeling: pseudo-source prototypes; modality fusion weights from domain discrepancy (addresses "reliability bias" between modalities).
- Consistency-Based Backtracking: update all student parameters with parameter backtracking against forgetting.
- Domain-Specific Updating: teacher updated only with domain-specific student parameters.
- +6.3 points on Synthia to SemanticKITTI.

## Limitations I see
- Different domain (point clouds); no numbers beyond one scenario in the abstract.

## Relations
- Teacher-student multimodal TTA with per-modality reliability weighting; relates to nguyen2026-up2d (teacher update gating) and li2026-calibrating.
