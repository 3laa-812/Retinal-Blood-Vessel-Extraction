## المسؤولية

بناء Streamlit UI، تجميع الوحدات في pipeline، إدارة contracts وconfig والتصدير وتجربة الاستخدام.

## Design principles

- افصل UI عن image-processing logic.
- لا تضع الخوارزميات داخل Streamlit pages.
- استخدم orchestrator واحدًا.
- سجل كل parameters لإعادة التشغيل.
- لا ترفع dataset أو outputs كبيرة إلى Git.
- وضّح أن التطبيق أكاديمي وليس أداة تشخيص.

## Architecture

Streamlit UI → Application Orchestrator → Dataset Loader → Preprocessing → Enhancement → Segmentation → Post-processing → Visualization/Export.
Evaluation module منفصل ويستقبل GT فقط في evaluation mode.

## Contracts

PipelineConfig يحتوي illumination_method وcontrast_method وenhancement_method وsegmentation_method وparameter dictionaries.
PipelineResult يحتوي green وpreprocessed وresponse وraw_mask وfinal_mask وoverlay وmetadata.
وثّق shapes وdtype وrange وchannel order وmask encoding.

## Pipeline

1. Extract green.
2. Correct illumination.
3. Enhance contrast.
4. Generate vessel response.
5. Segment response.
6. Post-process with optional FOV.
7. Create overlay.
8. Return stages and metadata.

Evaluation function منفصلة ولا تمرر GT إلى inference.

## Streamlit pages

### Home

وصف المشروع، dataset، methodology والقيود.

### Single Image Analysis

رفع صورة، اختيار enhancement وsegmentation، ضبط parameters، عرض input وgreen وpreprocessed وresponse heatmap وmask وoverlay، وقياس زمن المراحل.

### Dataset Experiments

تشغيل validation/labeled images، عرض per-image وmean/std، وتنزيل CSV/JSON. أظهر تنبيهًا عند غياب GT.

### Method Comparison

مقارنة Frangi وMatched Filter وMorphology على نفس الصورة والإعدادات.

### Export

تنزيل PNG mask وoverlay وmetrics CSV وconfig JSON.

## Caching and performance

استخدم Streamlit cache للبيانات والنتائج مع cache key يتضمن config. تجنب caching بلا حدود. أضف progress indicator للـ batch. قس زمن كل مرحلة ولا تدّع real-time قبل القياس.

## Validation and errors

تحقق من image format وRGB/RGBA/Grayscale. حول RGBA/grayscale بوضوح. تحقق من حجم الصورة والذاكرة. ارفض FOV mask غير المتوافق. اعرض رسائل مفهومة ولا تعرض stack trace للمستخدم النهائي. لا تسمح بتمرير GT إلى inference.

## Structure

app/streamlit_app.py
app/pages/
src/pipeline/orchestrator.py
src/pipeline/contracts.py
src/visualization/
src/export/
configs/
tests/test_pipeline_integration.py

## Integration sequence

1. اتفق مع العضوين على signatures.
2. استخدم mocks مؤقتة للاختبار فقط.
3. اربط preprocessing/enhancement.
4. اربط segmentation/post-processing.
5. اربط evaluation منفصلًا.
6. اختبر صورة DRIVE واحدة ثم batch.
7. أضف UI controls وexports.
8. نفذ clean-environment smoke test.

## Tests

pipeline shapes صحيحة؛ invalid image يعطي error مفهوم؛ تغيير config يغير cache key؛ inference يعمل دون GT؛ evaluation يتطلب GT؛ masks binary؛ exports قابلة للفتح؛ grayscale/small images لا تكسر UI.

## Deliverables and acceptance

Streamlit app، orchestrator/contracts، visualizations، exports، integration tests، README، screenshots/demo. يجب أن يعمل streamlit run app/streamlit_app.py وأن يستطيع المستخدم تجربة صورة دون تجهيز dataset. يجب أن يميز التطبيق بين inference والتقييم.