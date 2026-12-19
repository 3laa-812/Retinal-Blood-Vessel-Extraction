## الهدف

ضمان مقارنة عادلة وقابلة للتكرار ومنع اختيار parameters باستخدام test set.

## Dataset split

DRIVE يحتوي 20 training images مع annotations و20 test images. تحقق من أسماء الملفات وربط الصور بالـ GT وFOV.

- أنشئ validation split على مستوى الصور أو cross-validation من training set.
- وثّق IDs والـ random seed.
- لا تقسّم pixels عشوائيًا بين train وvalidation.
- لا تفترض وجود public test GT.
- لا تستخدم test data في اختيار parameters.

## Research questions

1. هل Green Channel أفضل baseline؟
2. هل illumination correction تحسن thin vessels أم تزيد false positives؟
3. ما أثر CLAHE؟
4. أي enhancement أفضل: Frangi أو Matched Filter أو Morphology؟
5. أي threshold strategy أكثر ثباتًا؟
6. هل cleanup يحسن F1 دون خفض Sensitivity بشدة؟
7. ما أثر FOV-aware evaluation؟
8. ما أكثر أنماط الأخطاء شيوعًا؟

## Baseline

Green channel → CLAHE → Frangi response → Otsu → FOV masking.
سجل baseline أولًا قبل إضافة التحسينات.

## Experiment matrix

| Group | Variable | Alternatives |
| --- | --- | --- |
| Preprocess | Illumination | none / Gaussian background / morphology |
| Contrast | CLAHE | conservative / medium / stronger |
| Denoise | Filter | none / median / Gaussian |
| Enhancement | Method | Frangi / Matched Filter / Morphology |
| Segmentation | Threshold | Otsu / Adaptive / Double |
| Cleanup | Morphology | none / components / closing |

نفذ staged experiments بدل full Cartesian grid غير الضروري.

## Parameter search

حدد ranges منطقية، واستخدم validation فقط. سجل كل config بصيغة JSON/YAML، seed، software versions، runtime، hardware، code commit. لا تحذف التجارب الفاشلة؛ سجل سبب الفشل.

## Metrics

داخل FOV: Sensitivity، Specificity، Precision، F1، Accuracy، ROC-AUC على continuous response، وBalanced Accuracy/MCC اختياريًا. اعرض per-image ثم mean ± std وأرفق confusion counts.

## Ablation

قارن baseline، baseline مع illumination correction، CLAHE، denoising، تبديل enhancement method، post-processing، وأفضل combination. الهدف معرفة مساهمة كل مرحلة.

## Qualitative analysis

اختر حالات thin vessels، bright regions، vessel crossings، background texture، وFOV boundaries. اعرض input/response/GT/prediction/overlay.

## Error analysis

False Negatives: contrast منخفض أو vessel رفيع أو denoising أو threshold مرتفع.
False Positives: texture أو optic disc أو noise أو enhancement زائد.
اشرح trade-off لكل تعديل.

## Reproducibility record

سجل experiment_id، split، image IDs، code commit، configuration، metrics، runtime، notes، output paths.
مثال: experiment_id=E-FRANGI-CLAHE-01؛ split=validation؛ enhancement=frangi؛ sigmas=[1,2,3]؛ threshold=otsu.

## Scientific integrity

لا تدّعِ أرقامًا لم تُحسب. لا تنشئ GT اصطناعيًا. لا تقارن methods على splits أو FOV مختلفة. اذكر صغر dataset وحدود التعميم. لا تقدم metrics كدليل سريري.