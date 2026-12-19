## المسؤولية

تحويل vessel response إلى binary mask، تنظيفه بحذر، وتنفيذ evaluation صحيح يحترم DRIVE وFOV.

## Thresholding

### Global Otsu

طبّق Otsu على normalized response. سجل threshold. قارن histogram داخل FOV مع histogram الصورة كلها.

### Adaptive

اختبر local mean/Gaussian threshold. اجعل block size وC قابلين للضبط، وتحقق من أن block size فردي ومناسب.

### Double threshold

High threshold يحدد strong vessels، وLow threshold يحدد weak candidates. اربط weak candidates بالمكونات المتصلة التي تحتوي strong pixels. وثّق 4/8 connectivity.

## Morphological cleanup

اختبر connected-component filtering وclosing لسد فجوات صغيرة وopening محدود وإزالة isolated noise. لا تستخدم minimum component size اعتباطيًا؛ قس أثره على Sensitivity وPrecision. طبق FOV masking وتأكد ألا تخرج أي pixels خارج المجال.

## FOV protocol

- اقرأ FOV mask الصحيح لكل صورة.
- تحقق من تطابق shape والمحاذاة.
- لا تخلط FOV mask مع vessel GT.
- استبعد pixels خارج FOV من TP/TN/FP/FN.
- حوّل encoding إلى Boolean بصورة صريحة.
- ارفع خطأ عند اختلاف الأبعاد بدل resize صامت.

## Metrics

TP: prediction vessel وGT vessel.
TN: prediction background وGT background.
FP: prediction vessel وGT background.
FN: prediction background وGT vessel.

Sensitivity/Recall = TP/(TP+FN)
Specificity = TN/(TN+FP)
Precision = TP/(TP+FP)
F1 = 2*Precision*Recall/(Precision+Recall)
Accuracy = (TP+TN)/(TP+TN+FP+FN)

استخدم zero_division policy موثقة. ROC-AUC يحتاج continuous scores. يمكن إضافة Balanced Accuracy وMCC. لا تعرض Accuracy وحدها بسبب عدم توازن vessel/background.

## Aggregation

اعرض per-image metrics، ثم mean وstandard deviation عبر الصور. أرفق pooled confusion counts كمعلومة إضافية مع التمييز بينها وبين mean per-image. لا تعامل pixels كعينات مستقلة في confidence intervals؛ وحدة التحليل صورة.

## Skeleton analysis — optional

استخدم skeletonization لحساب skeleton length وendpoints وbranch points وفق تعريف neighborhood موثق. هذا تحليل بنيوي إضافي وليس بديلًا عن pixel metrics. وثّق أثر spurs والـ pruning.

## API

- threshold_otsu(response, fov_mask, params)
- threshold_adaptive(response, fov_mask, params)
- threshold_double(response, low, high, fov_mask)
- postprocess_mask(mask, fov_mask, params)
- calculate_metrics(prediction, ground_truth, fov_mask)
- evaluate_dataset(predictions, ground_truths, fov_masks)

## Experiments

S1 Otsu vs Adaptive vs Double.
S2 FOV-aware vs naive evaluation.
S3 no cleanup vs each morphology operation.
S4 component-size sweep.
S5 low/high threshold combinations.
S6 pixel metrics vs skeleton statistics.
S7 false-positive/false-negative case analysis.

استخدم نفس validation split ونفس enhancement response عند مقارنة segmentation methods.

## Tests

- perfect prediction يعطي metrics مناسبة = 1.
- empty prediction مع GT غير فارغ يعكس FN.
- pixels خارج FOV لا تؤثر.
- shape mismatch يرفع exception.
- masks بأنواع dtype مختلفة تُفسر بصورة صحيحة.
- zero denominator لا ينتج NaN.
- thresholding لا يخرج pixels خارج FOV.
- لا تعديل in-place.

## Deliverables

src/segmentation، src/evaluation، tests، metrics CSV/JSON، overlays لـ TP/FP/FN، وerror analysis.

## Acceptance criteria

evaluation مستقل عن inference؛ metrics داخل FOV؛ parameters موثقة؛ نتائج per-image وmean/std؛ لا test leakage؛ التقرير يشرح trade-off بين Sensitivity وPrecision.