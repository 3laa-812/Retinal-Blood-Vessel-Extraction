## الملخص

مشروع أكاديمي متقدم لاستخراج الأوعية الدموية من صور قاع العين باستخدام Classical Image Processing فقط، دون Deep Learning. يعتمد على DRIVE Dataset ويقدم تطبيق Streamlit لعرض مراحل المعالجة والنتائج.

- الفريق: 3 أعضاء؛
- المدخل: صور Retinal Fundus RGB.
- المخرج: Binary Vessel Mask وخرائط استجابة ونتائج تقييم.
- القيود: لا CNN أو U-Net أو Transfer Learning أو أي نموذج Deep Learning.

## المشكلة والأهداف

تتأثر صور الشبكية بتفاوت الإضاءة، ضعف التباين، الضوضاء، اختلاف سماكة الأوعية، والأنسجة التي تشبه الأوعية. الهدف إبراز الأوعية الدقيقة وتقليل False Positives مع الحفاظ على اتصال البنية الوعائية.

الأهداف:

1. تحميل صور DRIVE وربطها بـ Vessel Ground Truth وFOV masks.
2. استخراج Green Channel.
3. تنفيذ illumination correction وCLAHE وdenoising اختياري.
4. مقارنة Frangi وMatched Filter وMorphological Enhancement.
5. مقارنة Otsu وAdaptive وDouble Threshold.
6. بناء morphology cleanup واعٍ بـ FOV.
7. حساب Sensitivity وSpecificity وPrecision وF1 وAccuracy وAUC عند توافر scores.
8. تطوير تطبيق تفاعلي وتوثيق التجارب.

## النطاق

داخل النطاق: filtering، Hessian-based vesselness، matched filters، morphology، thresholding، FOV-aware evaluation، Streamlit، error analysis.
خارج النطاق: Deep Learning، التشخيص الطبي، الادعاء بأداء سريري، أو تقييم test images دون Ground Truth متاح.

## Dataset protocol — DRIVE

تتكون DRIVE من 40 صورة: 20 training مع manual vessel annotations و20 test. تحقق من نسخة البيانات وأسماء الملفات والـ FOV masks قبل التنفيذ.

- استخدم الصور ذات GT للتطوير والتحقق.
- أنشئ validation split على مستوى الصور من training set أو استخدم cross-validation، ووثق IDs والـ seed.
- لا تضبط parameters باستخدام test set.
- لا تحسب metrics خارج FOV.
- إذا لم يتوفر public GT للاختبار، اعرض النتائج بصريًا فقط ولا تخترع أرقام تقييم.

## المنهجية

1. Load image وFOV mask والتحقق من shape/dtype.
2. Extract Green Channel من RGB.
3. Illumination Correction باستخدام Gaussian background estimation أو morphology.
4. Contrast enhancement باستخدام CLAHE، مع histogram equalization كـ baseline اختياري.
5. Denoising اختياري: Median أو Gaussian أو bilateral بعد قياس أثره على thin vessels.
6. Vessel enhancement: Frangi multiscale Hessian، Matched Filter متعدد الاتجاهات، وMorphological operators.
7. Normalize response إلى [0,1] مع منع division by zero.
8. Segmentation باستخدام Otsu أو Adaptive أو Double Threshold.
9. Post-processing محدود: component filtering، closing، opening عند الضرورة، وFOV masking.
10. Evaluate داخل FOV فقط.

## المقاييس

داخل FOV:

- TP: predicted vessel وGT vessel.
- TN: predicted background وGT background.
- FP: predicted vessel وGT background.
- FN: predicted background وGT vessel.

Sensitivity = TP / (TP + FN)
Specificity = TN / (TN + FP)
Precision = TP / (TP + FP)
F1 = 2 × Precision × Sensitivity / (Precision + Sensitivity)
Accuracy = (TP + TN) / (TP + TN + FP + FN)

استخدم zero-division policy موثقة. ROC-AUC يحتاج continuous response وليس binary mask فقط. اعرض per-image metrics ثم mean ± std؛ لا تعتمد على Accuracy وحدها.

## Architecture

- app/: Streamlit UI and pages.
- src/data/: dataset loader and validation.
- src/preprocessing/: green channel, illumination, CLAHE, denoising.
- src/enhancement/: Frangi, matched filter, morphology.
- src/segmentation/: thresholding and cleanup.
- src/evaluation/: metrics and dataset evaluation.
- src/pipeline/: orchestration and contracts.
- src/visualization/: overlays and plots.
- configs/: experiment parameters.
- tests/: unit and integration tests.
- reports/figures and reports/metrics.
- data/ and outputs/ are local/ignored, not committed.

## API contracts

- load_drive_sample(sample_id, split) returns a sample object.
- extract_green_channel(image_rgb) returns 2D image.
- correct_illumination(gray, config) returns corrected image.
- enhance_contrast(gray, config) returns enhanced image.
- enhance_vessels(image, method, config) returns float response map.
- segment_vessels(response, method, config) returns binary mask.
- postprocess_mask(mask, fov_mask, config) returns clean mask.
- evaluate_segmentation(prediction, ground_truth, fov_mask) returns metrics.
- run_pipeline(image, config, fov_mask=None) returns pipeline result.

Document shapes, dtypes, ranges, RGB/BGR order, and mask encoding. Evaluation GT must never enter inference pipeline.

## Streamlit application

Pages: Project Overview; Single Image Analysis; DRIVE Experiments; Method Comparison; Export.
Show input, green channel, preprocessed image, response map, binary mask, overlay, parameters, and runtime. Allow export of mask PNG, overlay PNG, metrics CSV, and config JSON. Never show quantitative scores for images without GT.

## Timeline

| Week | Deliverables |
| --- | --- |
| 1 | Repository, DRIVE loader, baseline, contracts |
| 2 | Preprocessing and enhancement methods |
| 3 | Segmentation, post-processing, metrics |
| 4 | Integration, Streamlit, initial comparisons |
| 5 | Ablation, tuning, error analysis |
| 6 | Final report, presentation, demo rehearsal |

For a four-week schedule, reduce experiment combinations, not the evaluation protocol.

## Definition of Done

- Clean environment can run the project from README.
- All modules have tests and documented parameters.
- Baseline is reproducible.
- Comparisons use same split, FOV, and evaluation procedure.
- Metrics are generated by code and linked to configurations.
- No data leakage.
- UI shows processing stages.
- Report includes failure cases and limitations.

## Risks

Over-enhancement creates false vessels; denoising/opening may erase thin vessels; thresholds may be unstable; FOV alignment errors invalidate metrics; small sample size limits generalization; batch processing may be slow. Mitigate with ablation, tests, per-image reporting, and runtime profiling.

## Deliverables

Repository, loader, preprocessing/enhancement, segmentation/evaluation, Streamlit app, experiment configs/results, figures, academic report, presentation, and live demo.

## References

DRIVE: https://drive.grand-challenge.org/
Frangi et al., Multiscale vessel enhancement filtering, MICCAI 1998.
Zuiderveld, Contrast Limited Adaptive Histogram Equalization, 1994.
OpenCV: https://docs.opencv.org/
scikit-image: https://scikit-image.org/docs/stable/