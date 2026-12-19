## Repository

app/، src/، configs/، tests/، notebooks/، reports/figures/، reports/metrics/، requirements.txt، README.md، .gitignore.
لا ترفع DRIVE images أو outputs كبيرة؛ أضف تعليمات تنزيل البيانات.

## Branch strategy

- main: stable.
- develop: optional integration branch.
- feat/member-1-preprocessing
- feat/member-2-segmentation-evaluation
- feat/member-3-streamlit-integration
- fix/short-description
- docs/short-description

## Issues

كل Issue تحتوي الهدف والسياق، الملفات المتأثرة، inputs/outputs أو API، acceptance criteria، tests، dependencies، owner وestimate.

## Pull requests

يجب أن تتضمن Summary، Related issue، Changes، API changes، Tests and results، screenshots عند الحاجة، known limitations، checklist لعدم رفع dataset/secrets.

لا تدمج PR يكسر main أو يغير contract دون تنسيق.

## Definition of Done

Implementation مكتمل؛ types/shapes/ranges موثقة؛ unit tests ناجحة؛ README/config محدث؛ reviewer وافق؛ لا بيانات أو secrets؛ النتائج مولدة من الكود.

## Code quality

أسماء واضحة، فصل UI عن processing، تجنب global mutable state وmagic numbers، type hints وdocstrings، تحقق من shape/dtype/channel order، لا تعديل in-place غير موثق، logging بدل print، ورسائل أخطاء واضحة.

## Environment

أنشئ virtual environment ووثق Python version. Dependencies المقترحة: numpy، scipy، opencv-python، scikit-image، matplotlib، pandas، streamlit، pillow، pytest.
لا تضف TensorFlow أو PyTorch لأن المشروع classical-only.

## .gitignore

.venv/
venv/
**pycache**/
.pytest_cache/
.ipynb_checkpoints/
.env
data/
outputs/
*.pyc
.DS_Store

يمكن تتبع figures النهائية وmetrics النهائية المختارة دون الملفات الكبيرة.

## Commit conventions

feat(preprocessing): add illumination correction
feat(enhancement): implement frangi response
feat(segmentation): add double threshold
test(evaluation): cover fov masking
docs: add experiment protocol
fix(app): handle grayscale uploads

## Integration checkpoints

Week 1 contracts + loader؛ Week 2 preprocessing/enhancement PR؛ Week 3 segmentation/evaluation PR؛ Week 4 integration/app؛ قبل التسليم clean clone + install + tests + demo.

## Code review checklist

RGB/BGR، binary mask encoding، float normalization، FOV alignment، threshold polarity، GT leakage، batch runtime، reproducibility.

## Release

أنشئ tag مثل v1.0.0-academic. تأكد من README installation/run/data setup، test command، sample outputs، report/presentation متطابقين مع code version، والقيود واضحة.