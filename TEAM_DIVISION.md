# توزيع المشروع على 10 أعضاء (الوظائف الأساسية + الكود)

**المشروع:** Rock Paper Scissors Classifier (`Classical CV + Independent CNN`)  
**عدد النماذج المستقلة:** 5 نماذج (`LBP + SVM`, `SIFT + KNN`, `HOG + Random Forest`, `ORB + Logistic Regression`, `CNN (TensorFlow/Keras)`) — بدون أي دمج بين النماذج (`No Model Fusion`).  
**التشغيل:** `python app.py` (الواجهة) | `python rps_classifier.py --data Data_Vision --include-cnn --no-show` (سطر الأوامر)

---

## ملخص التوزيع

| # | الدور | الوظيفة الأساسية | الملفات / النطاقات |
| :-: | :--- | :--- | :--- |
| 1 | الإعدادات وتحميل البيانات | توحيد الثوابت وفك الضغط وقراءة الداتاسيت وفحص التوازن | `config.py`, `dataset_utils.py` |
| 2 | معالجة الصور الأساسية | Grayscale, Gaussian Blur, Thresholding, Canny | `image_processing.py` (L24–217) |
| 3 | الكشف البصري (Contours & Harris) | استخراج حدود اليد وزوايا هاريس وعرضها بصريًا | `image_processing.py` (L223–320), `save_visual_cv_samples` |
| 4 | زيادة البيانات ومنع التسريب | Augmentation للـ Train فقط (Zero Data Leakage) | `augmentation.py`, `_prepare_feature_cache` |
| 5 | ميزات النسيج والشكل وPCA | استخراج LBP وHOG وتقليل الأبعاد بـ PCA | `feature_extraction.py` (L42–98, L200–232, L279–348) |
| 6 | النقاط المفتاحية وBoVW | تطوير RootSIFT وعرض Keypoints وORB وK-Means BoVW | `feature_extraction.py` (L101–197, L238–273, L351–375) |
| 7 | نموذج CNN المستقل | بناء وتدريب وحفظ شبكة CNN بـ TensorFlow/Keras | `cnn_model.py` (L18–163) |
| 8 | محرك التقييم وCLI | تدريب وتقييم الـ 5 نماذج وCV والتنبؤ الفردي وCLI | `evaluation.py` (L77–181, L263–922), `rps_classifier.py` |
| 9 | هيكل الواجهة والمعالجة البصرية | الثيم والحالة والتنقل وصفحتي Home وImage Processing | `app.py`, `gui/*` الأساسية, `dashboard.py`, `image_processing.py` |
| 10 | واجهة التدريب والمقارنة والتنبؤ | التدريب غير المتجمد والمقارنة وConfusion Matrix والتنبؤ | `gui/pages/models_page.py`, `gui/pages/image_prediction.py` |

---

## تفاصيل كل عضو

### 1. العضو الأول: الإعدادات وتحميل البيانات
- **الوظائف الأساسية:**
  - توحيد كل المسارات والأحجام ومعاملات الخوارزميات (`IMG_SIZE`, `KEYPOINT_IMG_SIZE`, `CNN_IMG_SIZE`, `TEST_SIZE`, `VOCAB_SIZE`, `RANDOM_STATE`).
  - قبول البيانات كمجلد أو ملف `.zip` وفك ضغطه تلقائيًا والبحث عن مجلدات `paper`, `rock`, `scissors`.
  - قراءة مسارات الصور وإنشاء التسميات الرقمية وحساب ملخص الأعداد.
- **الكود المسؤول عنه:**
  - `config.py` (L1–61)
  - `dataset_utils.py` (L16–92): `prepare_dataset_folder`, `find_dataset_root`, `list_images`, `get_dataset_summary`

### 2. العضو الثاني: خط معالجة الصور الأساسي (Preprocessing)
- **الوظائف الأساسية:**
  - بناء إعدادات المعالجة القابلة للحفظ `ProcessingConfig` لتوحيد المعالجة بين التدريب والتنبؤ.
  - تنفيذ العمليات الأساسية: التحويل إلى رمادي (`Grayscale`)، التنعيم (`Gaussian Blur`)، التعتيب بـ 6 طرق (`Thresholding`: `otsu_inv`, `otsu`, `binary`, `binary_inv`, `adaptive_mean`, `adaptive_gaussian`)، واكتشاف الحواف (`Canny`).
- **الكود المسؤول عنه:**
  - `image_processing.py` (L24–217): `ProcessingConfig`, `ensure_odd`, `to_grayscale`, `apply_gaussian_blur`, `apply_thresholding`, `apply_canny`, `process_image_pipeline`, `prepare_gray_for_features`

### 3. العضو الثالث: الكشف البصري (Contours & Harris Corners)
- **الوظائف الأساسية:**
  - اكتشاف حدود اليد الخارجية (`Contours`) بعد عزلها بعتبة `Otsu`، وحساب المساحة والمحيط ورسم `Convex Hull` و`Bounding Box`.
  - اكتشاف نقاط الزوايا عبر `Harris Corner Detection` وتحديد نقاط الاستجابة القوية ورسمها.
  - حفظ لوحة مقارنة بصرية للتقنيات (`cv_visual_techniques.png`).
- **الكود المسؤول عنه:**
  - `image_processing.py` (L223–320): `detect_hand_contours`, `detect_harris_corners`
  - `rps_classifier.py` (L292–318): `save_visual_cv_samples`

### 4. العضو الرابع: زيادة البيانات ومنع التسريب (Data Augmentation)
- **الوظائف الأساسية:**
  - تطبيق تحويلات واقعية على صور التدريب (القلب الأفقي، الدوران، التكبير/التصغير، السطوع والتباين، الضوضاء) باستخدام `BORDER_REPLICATE` لتفادي الحواف السوداء.
  - ضمان عدم حدوث **Data Leakage**: يتم تقسيم البيانات أولًا ثم تُضاف النسخ المعدّلة لمؤشرات التدريب فقط، مع عزلها في الكاش عن بيانات الاختبار وطيّات التحقق.
- **الكود المسؤول عنه:**
  - `augmentation.py` (L20–143): `AugmentationConfig`, `augment_image`, `preview_augmentations`, `build_augmented_training_set`
  - `evaluation.py` (L184–257): `_prepare_feature_cache` (جزء العزل والتوليد المتوازي)

### 5. العضو الخامس: استخلاص ميزات النسيج والشكل وPCA (LBP, HOG & PCA)
- **الوظائف الأساسية:**
  - استخراج هيستوغرام `LBP` (256 قيمة) لتمثيل نسيج الصورة، ومتجه `HOG` (1764 قيمة) لتمثيل تدرجات الحواف والشكل.
  - تطبيق تقليل الأبعاد `PCA` (يتدرّب على بيانات التدريب فقط) وحساب منحنى التباين التراكمي.
  - توفير دوال الفحص البصري لخريطة `LBP` وتدرجات `HOG`.
- **الكود المسؤول عنه:**
  - `feature_extraction.py`: `load_image`, `_prepare_gray`, `extract_lbp_features`, `extract_hog_features` (L42–98)، `extract_single_fixed_feature`, `extract_raw_features` (L200–232)، `fit_apply_pca`, `analyze_pca_variance`, `inspect_lbp`, `inspect_hog` (L279–348)

### 6. العضو السادس: النقاط المفتاحية المطوّرة وبناء القاموس البصري (RootSIFT, ORB & BoVW)
- **الوظائف الأساسية:**
  - تطوير `SIFT` بتحويل واصفاته إلى **RootSIFT** (`L1 -> sqrt -> L2`) وضبط عتبات الاستخراج، ورسم النقاط المفتاحية باتجاهها وحجمها (`detect_and_draw_sift`).
  - استخراج واصفات `ORB` السريعة، وتحويل الواصفات متغيرة الطول إلى متجهات ثابتة عبر **Bag of Visual Words (BoVW)** باستخدام `MiniBatchKMeans` على بيانات التدريب فقط.
- **الكود المسؤول عنه:**
  - `feature_extraction.py`: `create_detector`, `apply_rootsift`, `extract_descriptors`, `detect_and_draw_sift` (L101–197)، `build_vocabulary`, `encode_bovw` (L238–273)، `inspect_keypoints` (L351–375)

### 7. العضو السابع: نموذج CNN المستقل (TensorFlow/Keras)
- **الوظائف الأساسية:**
  - تجهيز صور `64x64x3 RGB` مطبّعة بين `[0, 1]`.
  - بناء وتدريب النموذج الخامس المستقل (`Conv2D 16/32/64` + `MaxPooling2D` + `Flatten` + `Dropout` + `Dense` + `Softmax`) مع `EarlyStopping` على شريحة تحقق داخلية من بيانات التدريب فقط.
  - حفظ وتحميل النموذج بصيغة `.keras` والتنبؤ بالاحتمالات.
- **الكود المسؤول عنه:**
  - `cnn_model.py` (L18–163): `prepare_cnn_image`, `build_cnn_model`, `train_cnn_model`, `save_cnn_model`, `load_cnn_model`, `predict_cnn_batch`

### 8. العضو الثامن: محرك التدريب والتقييم العادل وواجهة CLI
- **الوظائف الأساسية:**
  - تدريب ومقارنة النماذج الخمسة المستقلة على **نفس التقسيم الطبقي (`Stratified Train/Test Split`)**.
  - حساب `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `Train/Pred Time`, `Stratified K-Fold CV`، والمقارنة قبل وبعد `PCA`.
  - دالة التنبؤ بصورة واحدة باستخدام أي نموذج مستقل مع استخراج درجة الثقة، وتشغيل المشروع عبر CLI مع الحفاظ على `rps_classifier.py` الأصلي.
- **الكود المسؤول عنه:**
  - `evaluation.py` (L77–181 وL263–922): المصنفات، `PIPELINE_REGISTRY`, `_fit_and_eval_once`, `_run_cross_validation`, `run_experiment`, `list_saved_models`, `predict_single_image`
  - `rps_classifier.py` (L101–407): `PIPELINES`, `evaluate_model`, `predict_image`, `parse_args`, `main`

### 9. العضو التاسع: هيكل الواجهة، الثيم، وصفحة البداية والمعالجة البصرية
- **الوظائف الأساسية:**
  - تصميم الثيم الداكن المنسّق وتنسيق مخططات `Matplotlib` والمكونات القابلة لإعادة الاستخدام (`SectionCard`, `ImagePreviewBox`, `DarkChartFrame`).
  - إدارة الحالة المشتركة `AppState` والتنقل بين الصفحات الأربع في `RPSVisionApp`.
  - بناء صفحة **Home & Dataset** (ملخص الداتاسيت والنماذج وتصفح الصور) وصفحة **Image Processing** (تشغيل الفلاتر وعرض `Contours` و`Harris` و`SIFT Keypoints` بصريًا).
- **الكود المسؤول عنه:**
  - `app.py` (L1–9)، `gui/theme.py` (L1–59)، `gui/state.py` (L19–67)، `gui/widgets.py` (L17–151)، `gui/app.py` (L18–144)
  - `gui/pages/dashboard.py` (L19–277)
  - `gui/pages/image_processing.py` (L28–267)

### 10. العضو العاشر: واجهة التدريب غير المتجمد والمقارنة والتنبؤ
- **الوظائف الأساسية:**
  - بناء صفحة **Models & Results**:
    - تبويب **Train Models**: تدريب أي مجموعة من النماذج الخمسة في خيط خلفي (`threading.Thread` + `queue.Queue` + `after()`) لمنع تجميد الواجهة، مع شريط التقدم والإلغاء الآمن.
    - تبويب **Results & Comparison**: رسم بياني للمقارنة (مع تبديل قبل/بعد PCA)، عارض `Confusion Matrix`، وجدول التقييم الأساسي.
  - بناء صفحة **Classify Image**: اختيار صورة من الجهاز، اختيار أي نموذج منفرد من النماذج الخمسة، وعرض التصنيف المتوقع مع درجة الثقة وأشرطة الاحتمالات وزمن الاستدلال.
- **الكود المسؤول عنه:**
  - `gui/pages/models_page.py` (L24–565)
  - `gui/pages/image_prediction.py` (L30–364)
