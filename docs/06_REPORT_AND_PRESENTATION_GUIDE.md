## هيكل التقرير

1. Introduction: background، problem، objectives، scope.
2. Literature Review: retinal vessel segmentation، Green Channel، CLAHE، Frangi، Matched Filters، morphology، thresholding.
3. Dataset & Preprocessing: DRIVE، FOV، split، preprocessing.
4. Proposed Method: pipeline، enhancement، thresholding، cleanup، parameter selection.
5. Implementation: architecture، Python packages، APIs، Streamlit، tests.
6. Experiments & Results: baseline، protocol، metrics، tables، qualitative results، ablation، runtime.
7. Discussion: Sensitivity/Precision trade-off، thin-vessel errors، FP/FN، FOV، limitations.
8. Conclusion & Future Work: achievements backed by results، limitations، future classical methods.

## Figures

Pipeline diagram؛ DRIVE sample/FOV؛ Green Channel؛ illumination correction؛ CLAHE؛ Frangi response؛ Matched Filter response؛ threshold outputs؛ final overlays؛ FP/FN cases.

## Tables

Dataset split؛ parameters؛ method comparison؛ per-image metrics؛ mean ± std؛ ablation؛ runtime per stage.

## 14-slide presentation

1 Title/team.
2 Motivation.
3 Problem.
4 Objectives/constraints.
5 DRIVE.
6 Image challenges.
7 Pipeline.
8 Preprocessing.
9 Enhancement methods.
10 Segmentation/post-processing.
11 Evaluation protocol/metrics.
12 Results.
13 Streamlit demo.
14 Conclusion/limitations/future work.

## Demo script (3–5 minutes)

افتح Home، ارفع صورة، اعرض Green Channel وpreprocessing، بدّل Frangi/Matched Filter، اعرض response map، بدّل threshold، اعرض mask/overlay، اعرض metrics فقط إن كانت الصورة labeled ضمن split صالح، ثم صدّر mask وconfig.

## streamlitExpected questions

لماذا Green Channel؟ غالبًا تملك تباينًا مناسبًا للأوعية في fundus images، ويجب دعم الاختيار بالتجارب.
لماذا Frangi؟ يستخدم Hessian multiscale لتمييز تراكيب شبيهة بالأنابيب، لكنه حساس للـ scales والضوضاء.
لماذا Matched Filter؟ يبرز تراكيب خطية باتجاهات محددة ويحتاج kernels مناسبة.
لماذا CLAHE؟ يحسن local contrast مع الحد من تضخيم الضوضاء، لكن الإعدادات القوية قد تزيد texture.
لماذا FOV؟ لاستبعاد المنطقة خارج مجال الرؤية من التقييم.
لماذا لا Deep Learning؟ لأن نطاق المشروع يركز على الطرق الكلاسيكية القابلة للتفسير.
هل هو تشخيص؟ لا، تطبيق بحثي أكاديمي فقط.

## كتابة النتائج

لا تكتب أرقامًا متوقعة كأنها نتائج. اربط كل رقم بملف metrics/config وcommit. اذكر عدد الصور وطريقة aggregation، mean per-image أو pooled، وناقش الحالات الفاشلة. لا تقارن أرقام منشورة ببروتوكول مختلف دون تنبيه.

## References

DRIVE: https://drive.grand-challenge.org/
Frangi et al. (1998), Multiscale vessel enhancement filtering.
Zuiderveld (1994), Contrast Limited Adaptive Histogram Equalization.
Soares et al. (2006), Retinal vessel segmentation using 2-D Gabor wavelet and supervised classification — literature context only.
OpenCV: https://docs.opencv.org/
scikit-image: https://scikit-image.org/docs/stable/