## المشروع

مشروع أكاديمي متقدم لاستخراج الأوعية الدموية من صور الشبكية باستخدام Classical Image Processing فقط، على DRIVE Dataset مع Streamlit application. لا يسمح باستخدام Deep Learning.

## مواصفات

- الفريق: 3 أعضاء.
- Dataset: DRIVE.
- Output: binary vessel mask + visualization + evaluation.
- No CNN / U-Net / Transfer Learning.

## فهرس الوثائق

1. 00_PROJECT_MASTER_PLAN.md — وصف المشروع والأهداف والمنهجية والمعمارية والجدول الزمني.
2. 01_TEAM_MEMBER_1_PREPROCESSING_ENHANCEMENT.md — Green Channel وillumination وCLAHE وdenoising وFrangi وMatched Filter.
3. 02_TEAM_MEMBER_2_SEGMENTATION_EVALUATION.md — thresholding وmorphology وFOV-aware evaluation وmetrics.
4. 03_TEAM_MEMBER_3_APPLICATION_INTEGRATION.md — contracts وpipeline وStreamlit وcaching وexports.
5. 04_EXPERIMENT_PROTOCOL.md — splits وexperiments وablation وreproducibility.
6. 05_GITHUB_WORKFLOW_AND_QUALITY.md — branches وPRs وquality وenvironment.
7. 06_REPORT_AND_PRESENTATION_GUIDE.md — report وfigures وslides وdemo.

## ترتيب الاستخدام

اقرأ Master Plan؛ اتفقوا على contracts؛ حوّلوا كل خطة إلى GitHub Issues؛ اقرأوا Experiment Protocol قبل ضبط parameters؛ اتبعوا GitHub workflow؛ واستخدموا Report Guide بعد إنتاج النتائج الفعلية.

## تنبيهات علمية

- DRIVE يضم 20 training images مع annotations و20 test images؛ لا تفترض وجود public test GT.
- لا تضبط parameters باستخدام test set.
- احسب metrics داخل FOV فقط.
- اعرض per-image metrics وmean ± std.
- لا تعتمد على Accuracy وحدها.
- لا تكتب نتائج رقمية قبل تشغيل التجارب.
- المشروع ليس أداة تشخيص طبي.

## Dataset

المصدر الرسمي: https://drive.grand-challenge.org/

## تشغيل متوقع بعد التنفيذ

1. إنشاء virtual environment.
2. تثبيت requirements.txt.
3. وضع dataset محليًا وفق تعليمات المشروع.
4. تشغيل Streamlit عبر: streamlit run app/streamlit_app.py

لا ترفع dataset إلى Git.

## Definition of Done

الوحدات متكاملة، الاختبارات ناجحة، التطبيق يعمل من بيئة نظيفة، التجارب قابلة لإعادة الإنتاج، والتقرير يعرض النتائج الفعلية والقيود.