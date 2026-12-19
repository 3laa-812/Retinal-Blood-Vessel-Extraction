## المسؤولية

بناء تجهيز صور الشبكية وخرائط استجابة الأوعية. لا تتولى إخراج final binary mask؛ سلّم response maps مستقرة وموثقة إلى العضو الثاني.

## Inputs and outputs

Input: RGB fundus image وإعدادات.
Outputs: Green Channel، corrected image، CLAHE image، optional denoised image، vessel response map لكل method، metadata للـ parameters والـ normalization.

## Green Channel

- تأكد أن الصورة RGB وليست BGR.
- استخرج القناة الثانية index 1.
- تحقق من dtype/range وحافظ على shape.
- اختبر صورة اصطناعية تختلف قيم قنواتها لضمان صحة الاستخراج.

## Illumination correction

نفذ وقارن طريقتين على الأقل:

1. Gaussian background estimation ثم طرح الخلفية أو القسمة عليها.
2. Morphological opening/closing أو top-hat وفق polarity.
اختر kernel أكبر من عرض الوعاء المستهدف. تجنب clipping المفرط، وطبّق normalization آمنًا، ولا تغير الأبعاد. وثّق additive أو multiplicative correction.

## Contrast enhancement

استخدم CLAHE مع clipLimit وtileGridSize قابلين للضبط. ابدأ بقيم محافظة. قارن histogram equalization كـ baseline اختياري. احتفظ بصور قبل وبعد وhistograms لتفسير الأثر.

## Denoising

قارن no filter مع Median وGaussian، ويمكن اختبار bilateral. لا تعتمد denoising تلقائيًا قبل إثبات أنه لا يزيل thin vessels. سجل downstream Sensitivity وFalse Positive rate.

## Vessel enhancement

### Frangi

- Multiscale Hessian eigenvalues.
- اضبط sigma range بما يناسب سماكة الأوعية.
- تحقق من polarity بعد preprocessing.
- احتفظ باستجابة float normalized ولا تحولها إلى binary.

### Matched Filter

- أنشئ kernels خطية/قضيبية بعدة orientations وwidths.
- خذ maximum response عبر الاتجاهات.
- تعامل مع padding وحدود الصورة بصورة ثابتة.
- وثّق normalization.

### Morphological enhancement

اختبر black-hat/top-hat وفق polarity، وstructuring elements متعددة الأحجام عند الحاجة. تجنب opening/erosion القوي.

## API مقترحة

- extract_green_channel(image_rgb)
- correct_illumination(gray, method, params)
- enhance_contrast(gray, method, params)
- denoise_image(image, method, params)
- frangi_response(image, sigmas, params)
- matched_filter_response(image, angles, widths, params)
- morphology_response(image, params)

## Experiments

| ID | Experiment | Record |
| --- | --- | --- |
| P1 | Green channel baseline | visual/downstream metrics |
| P2 | illumination correction | sensitivity and FP |
| P3 | CLAHE sweep | clipLimit/tileGridSize |
| P4 | denoising alternatives | thin vessel preservation |
| E1 | Frangi scales | response and metrics |
| E2 | matched filter orientations | runtime and metrics |
| E3 | morphology | response quality |
| E4 | combinations | ablation |

لا تختَر parameters باستخدام test labels.

## Tests

- RGB channel selection صحيح.
- shape محفوظ.
- constant/empty image لا ينتج NaN أو Inf.
- output range/dtype موثق.
- Frangi وMatched Filter ينتجان finite response.
- invalid parameters ترفع ValueError واضحًا.
- الصور الصغيرة لا تفشل بسبب kernel غير مناسب.
- polarity tests لكل filter.

## Deliverables

src/preprocessing، src/enhancement، unit tests، config، figures قبل/بعد، parameter comparison، وتوثيق الاختيارات.

## Acceptance criteria

API ثابتة؛ لا تعديل in-place غير موثق؛ كل مرحلة قابلة للتشغيل منفردة؛ response map finite؛ لا binary segmentation داخل هذه الوحدة؛ parameters قابلة لإعادة الإنتاج.

## Team coordination

مع Member 2: سلّم normalized response map واشرح polarity/range. مع Member 3: وفر functions قابلة للاستدعاء وconfig واضحًا للواجهة. لا تغيّر signatures دون اتفاق.