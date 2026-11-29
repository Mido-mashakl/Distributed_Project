المطلوب إننا نبني Desktop Application كاملة تقدر تشغّل Algorithms بثلاث طرق مختلفة، وتراقب الأداء، وتقارن النتائج، وتثبت إن الـ Distributed Processing فعلاً مفيد.

# **إحنا مطلوب مننا نبني إيه؟**

مطلوب نعمل برنامج Desktop Application باستخدام Python.

المستخدم يفتح البرنامج، ويقدر يختار Algorithm، ويرفع Dataset أو يولّد Dataset بنفسه، وبعدها يختار طريقة تنفيذ الـ Algorithm.

عندنا 3 Execution Modes:

| Mode | الاسم | التنفيذ |
| --- | --- | --- |
| Mode 1 | Sequential Processing | البرنامج ينفّذ العمليات واحدة ورا التانية باستخدام Process واحدة. |
| Mode 2 | Multi-Core Processing (Multiprocessing) | نقسم الـ Workload لأجزاء، وكل Process تنفّذ جزء على CPU Core. |
| Mode 3 | Distributed Processing (Dask Distributed) | نوزّع الـ Tasks على مجموعة Workers عن طريق Dask Scheduler، وممكن الـ Workers يكونوا على أجهزة مختلفة. |

```
Mode 1:  Process 1

Mode 2:  Worker 1   Worker 2   Worker 3

Mode 3:  Dask Scheduler
              ↓
         Worker 1   Worker 2   Worker 3
```

# **2. المطلوب تنفيذه بالتفصيل**

الملف محدد 4 مكونات أساسية للبرنامج.

## **A. Graphical User Interface (GUI)**

محتاجين Desktop Application احترافية، والمستخدم يقدر من خلالها:

- يختار الـ Algorithm.
- يرفع Dataset.
- يولّد Synthetic Dataset.
- يختار Execution Mode.
- يحدد عدد Workers.
- يحدد Chunk Size.
- يبدأ ويوقف التجارب.
- يتابع Progress.
- يشوف حالة كل Worker.
- يعرض النتائج ويقارن الأداء.
- يصدر Experimental Reports.

## **B. Computational Engine**

ده أهم جزء في المشروع، وهو المسؤول عن تنفيذ الـ Algorithms.

مطلوب 3 Execution Modes لكل Problem:

| Mode | Technology |
| --- | --- |
| Sequential | Python العادي |
| Multi-Core | Python Multiprocessing |
| Distributed | Dask Distributed |

لازم نفس الـ Algorithm يكون ليه تنفيذ بالطرق الثلاثة، علشان المقارنة تبقى عادلة.

## **C. Monitoring and Performance Engine**

أثناء التشغيل لازم نقدر نقيس:

- Execution Time.
- CPU Utilization.
- Memory Consumption.
- Number of Workers.
- Completed Tasks.
- Failed Tasks.
- Task Execution Time.
- Communication Overhead.

يعني مش كفاية نعرف البرنامج خلص في كام ثانية، لازم نعرف استهلك موارد قد إيه، والـ Workers اشتغلوا بكفاءة ولا لأ.

## **D. Results and Visualization Engine**

هنحتاج Charts توضح:

- Execution Time Comparison.
- Speedup.
- Efficiency.
- Scalability.
- Worker Utilization.
- Memory Consumption.
- Task Distribution.

# **الـ Three Computational Problems**

دي أهم نقطة في المشروع: مطلوب تنفيذ 3 أنواع من الـ Computational Problems.

## **Problem 1: Large-Scale K-Means Clustering**

المطلوب تنفيذ الخطوات دي:

1. Generate أو Load Dataset فيها Numerical Points.
2. Initialize عدد K من Cluster Centers.
3. نحسب Distance بين كل Point والـ Centers.
4. كل Point تروح لأقرب Cluster.
5. نحسب New Cluster Centers.
6. نكرر العملية لحد ما يحصل Convergence أو نوصل لـ Maximum Iterations.

**هننفذه إزاي في الـ 3 Modes؟**

| Mode | التنفيذ |
| --- | --- |
| Sequential | Process واحدة تحسب كل النقاط |
| Multi-Core | نقسم النقاط إلى Chunks، وكل Worker يحسب Assignments وPartial Sums |
| Distributed | نوزّع الـ Chunks على Dask Workers، ونجمع النتائج لتحديث الـ Centers |

مهم جداً: الملف بيقول إننا لازم نكتب K-Means يدويًا، ومسموح نستخدم Scikit-learn فقط للتحقق من النتائج، مش لتنفيذ الـ Main Algorithm.

**التجارب المطلوبة:**

- Dataset فيها 10,000 Points.
- Dataset فيها 100,000 Points.
- Dataset فيها 1,000,000 Points.
- نجرب أعداد مختلفة من Clusters.
- نجرب أعداد مختلفة من Workers.
- نقارن Execution Time وClustering Quality.
- نقارن عدد Iterations للوصول إلى Convergence.

## **Problem 2: Large-Scale Graph Processing**

هنا بنتعامل مع Graph، والـ Graph عبارة عن Nodes مرتبطة ببعض عن طريق Edges.

مثلاً:

- Social Network: الأشخاص Nodes والـ Friendships Edges.
- Transportation Network: المدن Nodes والطرق Edges.
- Communication Network: الأجهزة Nodes والاتصالات Edges.

مطلوب نعمل 4 Algorithms:

| Algorithm | وظيفته |
| --- | --- |
| BFS | يزور الـ Nodes بطريقة Breadth-First |
| Shortest Path | يجيب أقصر مسار بين Nodes |
| PageRank | يحدد أهمية الـ Nodes |
| Degree Centrality | يحسب عدد الاتصالات لكل Node |

هننفّذهم Sequential وMultiprocessing وDask Distributed.

وفي الـ Parallel Processing مطلوب مثلاً:

- نوزع Independent Source-Node Searches.
- نوزع PageRank Computations.
- نجمع Partial Calculations.
- نعمل Synchronization لما الـ Algorithm يحتاج تحديثات متكررة.

**التجارب المطلوبة:**

- Graphs بأعداد Nodes وEdges مختلفة.
- مقارنة Execution Time.
- دراسة تأثير Graph Density.
- قياس Communication Overhead.
- تحليل صعوبة Parallelizing Algorithms اللي فيها Dependencies.

نقطة مهمة: مش كل Graph Algorithm سهل يتقسم. مثلاً BFS فيه اعتماد بين مستويات البحث، وPageRank فيه Iterations بتعتمد على نتائج الـ Iteration السابقة. ودي من الحاجات اللي المشروع عايزكم تدرسوها عملياً.

## **Problem 3: Large-Scale Monte Carlo Simulation**

ده Simulation Engine بيحاكي سيناريوهات مالية كتير علشان يقدّر المخاطر المحتملة على Investment Portfolio.

مثلاً عندك Portfolio قيمتها 100,000 جنيه، وعايز تعرف ممكن قيمتها تبقى كام بعد فترة معينة في سيناريوهات السوق المختلفة.

المطلوب:

1. Generate Random Market Scenarios.
2. Simulate Portfolio Values.
3. Calculate Average Portfolio Return.
4. Calculate Probability of Financial Loss.
5. Calculate Value at Risk (VaR).
6. Estimate Worst-Case Portfolio Outcomes.

هنقسّم عدد الـ Simulations على الـ Processes أو Dask Workers، وكل واحد ينفّذ جزء ويرجع Statistical Results، وبعد كده نجمع النتائج.

**التجارب المطلوبة:**

Simulations

100,000

1,000,000

10,000,000

ونقارن Execution Time وStatistical Results، وندرس إزاي زيادة عدد Simulations بتأثر على Accuracy.

---

# **4. Advanced Requirements**

دي مجموعة Features إضافية لازم تكون موجودة، ودي اللي هتخلي المشروع فعلاً Distributed Processing Project مش مجرد تطبيق بيشغّل Algorithms.

### **4.1 Dynamic Task Scheduling**

يعني إيه Scheduling؟

تخيل عندك 100 Task و4 Workers.

عندنا طريقتين:

**Static Scheduling**

بنوزع الـ Tasks قبل ما التنفيذ يبدأ.

مثلاً:

| Worker | Tasks |
| --- | --- |
| Worker 1 | 1–25 |
| Worker 2 | 26–50 |
| Worker 3 | 51–75 |
| Worker 4 | 76–100 |

المشكلة إن ممكن Worker يخلص بدري وWorker تاني لسه شغال.

**Dynamic Scheduling**

الـ Worker أول ما يخلص Task، ياخد Task جديدة متاحة.

وده بيساعد في Load Balancing خصوصاً لو الـ Tasks مش كلها بتاخد نفس وقت التنفيذ.

المطلوب نطبق الطريقتين ونقارن الأداء.

### **4.2 Load Balancing**

الهدف إننا نمنع إن Worker يكون عليه شغل كتير جداً، والباقي قاعدين Idle.

مطلوب مننا:

- نقيس Execution Time لكل Worker.
- نحدد هل فيه Workload Imbalance.
- نطبق Load Balancing Strategy.
- نقارن قبل وبعد التحسين.

### **4.3 Fault Tolerance**

دي من أهم مميزات Distributed Systems.

معناها إن لو Worker وقع أثناء التنفيذ، النظام يقدر يتعامل مع المشكلة.

المطلوب نعمل Scenario بالشكل ده:

1. نبدأ Distributed Computation.
2. نعمل Terminate أو Simulate Failure لأحد الـ Workers.
3. نكتشف إن Worker وقع.
4. نحاول Recover أو Reschedule للـ Unfinished Tasks.
5. نكمل الحساب لو استراتيجية الاسترجاع تسمح.
6. نظهر Failure وRecovery Information في GUI.

**هنستخدم Dask Distributed في الموضوع ده.**

Dask بيدعم إعادة تنفيذ Tasks عند فشلها حسب إعدادات الـ Scheduler والـ Workers، وممكن نستخدم `retries` لبعض المهام.

لكن خلي بالك: مش معنى إن Worker وقع إن كل حاجة هتتعافى تلقائياً. لازم نصمم الـ Tasks بحيث تكون قابلة لإعادة التنفيذ، ونتعامل مع النتائج اللي اتجمعت قبل الفشل بطريقة صحيحة.

### **4.4 Chunk-Size Optimization**

الـ Chunk هو جزء من الـ Dataset بنبعته للـ Worker علشان يعالجه.

المطلوب نجرب:

Chunk Size

100

1,000

10,000

50,000

ليه ده مهم؟

تخيل عندك مليون Point:

- Chunk Size = 100: هيطلع عندك 10,000 Task.
- Chunk Size = 10,000: هيطلع عندك 100 Task.
- Chunk Size = 50,000: هيطلع عندك 20 Task.

الـ Small Chunks ممكن تزود Task Scheduling وCommunication Overhead.

الـ Large Chunks ممكن تقلل عدد الـ Tasks، لكن تستهلك RAM أكتر وتقلل مرونة توزيع الشغل.

المطلوب ندرس تأثير Chunk Size على:

- Task Creation Overhead.
- Communication Overhead.
- Worker Utilization.
- Memory Consumption.
- Total Execution Time.

### **4.5 Performance Monitoring**

لازم البرنامج يراقب النظام أثناء التنفيذ، ويعرض:

- CPU Usage.
- RAM Usage.
- Active Workers.
- Completed Tasks.
- Failed Tasks.
- Current Execution Time.
- Progress Percentage.

---

# **5. تصميم الـ GUI المطلوب**

الملف محدد 6 Screens أساسية.

**Screen 1 — Main Dashboard**

تعرض اسم التطبيق، الـ Algorithms، Execution Modes، CPU Cores، System Memory وآخر التجارب.

**Screen 2 — Algorithm Selection**

المستخدم يختار K-Means أو Graph Processing أو Monte Carlo، ويظهر له وصف مختصر للـ Algorithm المختار.

**Screen 3 — Experiment Configuration**

تحديد Dataset Size وWorkers وChunk Size وExecution Mode وباقي Parameters، ومنها Number of Clusters (أو Parameters خاصة بالـ Algorithm)، وNumber of Repetitions، وRandom Seed.

**Screen 4 — Execution Monitoring**

متابعة Progress والـ Workers والـ CPU والـ RAM والـ Tasks أثناء التنفيذ.

فيه شرط مهم جداً في Screen 4: الـ GUI لازم تفضل Responsive أثناء تشغيل الـ Computation.

يعني مينفعش نشغّل Algorithm تقيل على نفس الـ GUI Thread، وإلا البرنامج هيهنّج ومش هيستجيب.

هنحتاج Background Execution أو Worker Thread/Process حسب الـ Architecture.

**Screen 5 — Performance Comparison**

مقارنة Sequential وMultiprocessing وDistributed.

**Screen 6 — Experiment History**

حفظ التجارب السابقة ومقارنتها وتصدير CSV وPDF.

---

# **6. إزاي نقيس نجاح المشروع؟**

الملف محدد 6 Performance Metrics.

| Metric | معناها |
| --- | --- |
| Execution Time | الوقت اللي استغرقه التنفيذ |
| Speedup | قد إيه التنفيذ المتوازي أسرع من Sequential |
| Parallel Efficiency | مدى كفاءة استخدام الـ Workers |
| Scalability | الأداء بيتغير إزاي مع زيادة حجم البيانات والموارد |
| Communication Overhead | الوقت والتكلفة الناتجين عن تبادل البيانات والنتائج |
| Memory Consumption | استهلاك الـ RAM |

أهم معادلتين لازم تفهمهم:

**1. Speedup**

$$
speedup = T_{sequential} / T_{Parallel}
$$

مثلاً لو Sequential أخد 100 ثانية، وMultiprocessing أخد 25 ثانية: يعني حققنا 4x Speedup.

**2. Parallel Efficiency**

$$
Efficiency = \frac{speedup}{Number \ of \ Workers} \ * 100
$$

لو عندنا 4 Workers وحققنا 4x Speedup: يبقي efficiency 100%

وده مثال مثالي للتوضيح، مش شرط نوصل له عملياً.

---

# **الـ Technologies اللي هنستخدمها**

دلوقتي ننتقل لأهم سؤال: هنستخدم إيه علشان نبني المشروع؟

أنا أرشح الـ Stack ده:

**Python:** اللغة الأساسية لكل المشروع.

**Dask Distributed:** ال Distributed Scheduler وWorkers وتنفيذ Tasks.

**Multiprocessing:** تشغيل Tasks على أكتر من Process.

**PySide6 (Qt):** بناء Desktop GUI احترافية. استخدمناه بدل Streamlit لأن المطلوب Desktop Application فعلاً، ولأن Streamlit تطبيق ويب بيعيد تشغيل السكريبت مع كل تفاعل، وده بيصعّب Start/Stop والمراقبة اللحظية وشرط إن الـ GUI تفضل Responsive.

**NumPy:** ال Numerical Operations وArray Processing.

**psutil:** ال CPU وRAM Monitoring.

**Matplotlib:** رسم الـ Charts وPerformance Visualization، وبتتدمج جوه واجهة PySide6.

**Pandas:** تنظيم النتائج وتصدير CSV.

**ReportLab:** توليد PDF Performance Report (مطلوب في Screen 6).

**Scikit-learn وNetworkX:** للتحقق من صحة النتائج فقط (K-Means والـ Graph Algorithms). مش بنستخدمهم في تنفيذ الـ Main Algorithms.

**pytest:** الـ Testing.

**الإصدار:** Python 3.14، والمكتبات ومعاها النسخ في `requirements.txt`.

---

# **الـ Project Architecture**

```

Distributed_Project/
│
├── main.py                   # PySide6 desktop application entry point
├── requirements.txt
├── Readme.md
│
├── gui/                      # Screens 1-6 (PySide6)
│
├── algorithms/
│   ├── kmeans.py
│   ├── graph.py
│   └── monte_carlo.py
│
├── execution/
│   ├── sequential.py
│   ├── multiprocessing_engine.py
│   └── dask_engine.py
│
├── distributed/
│   ├── scheduler.py
│   ├── load_balancer.py
│   └── fault_tolerance.py
│
├── monitoring/
│   ├── system_monitor.py
│   └── performance_metrics.py
│
├── visualization/
│   ├── charts.py
│   └── reports.py
│
├── data/
│   └── datasets/
│
├── results/
│
├── notebooks/
│   ├── kmeans_experiments.ipynb
│   ├── graph_experiments.ipynb
│   └── monte_carlo_experiments.ipynb
│
└── tests/
    ├── test_kmeans.py
    ├── test_graph.py
    └── test_monte_carlo.py
```

---

# **تجهيز البيئة (Setup)**

كل الفريق لازم يشتغل على نفس إصدار Python (3.14) ونفس نسخ المكتبات.

**Windows (PowerShell):**

```
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**التأكد إن التثبيت شغال:**

```
python --version
python -c "import numpy, pandas, dask, distributed, psutil, matplotlib, PySide6; print('OK')"
```

**ملاحظات:**

- فولدر `.venv` مش بيترفع على Git.
- أي مكتبة جديدة تتضاف في `requirements.txt` بنسختها، وتتبلّغ للفريق.
- على Windows لازم أي كود بيستخدم Multiprocessing أو Dask يكون جوه `if __name__ == "__main__":`.

---

# **خطة تنفيذ المشروع خلال 10 أيام**

الملف محدد مدة المشروع بـ 10 أيام، وفريق من 5 إلى 7 طلاب.

أنا شايف إننا لازم نقسم الشغل صح، ومش نبدأ بالـ GUI من أول يوم.

دي خطة مقترحة للتنفيذ:

1. **Day 1 — Setup & Architecture**
    - تثبيت Python والـ Libraries.
    - اختبار Dask.
    - إنشاء Project Structure.
    - الاتفاق على Interfaces بين أجزاء المشروع.
2. **Day 2 — K-Means**
    - Sequential Implementation.
    - Multiprocessing Implementation.
    - Distributed Implementation.
    - اختبار صحة النتائج.
3. **Day 3 — Monte Carlo**
    - تنفيذ Simulation.
    - تقسيم الـ Workload.
    - تنفيذ Modes الثلاثة.
    - حساب VaR وProbability of Loss.
4. **Day 4 — Graph Processing**
    - BFS.
    - Shortest Path.
    - PageRank.
    - Degree Centrality.
    - تنفيذ Parallel Approaches.
5. **Day 5 — Advanced Distributed Features**
    - Static وDynamic Scheduling.
    - Load Balancing.
    - Chunk Optimization.
    - Fault Tolerance.
6. **Day 6 — Monitoring**
    - CPU وRAM Monitoring.
    - Worker Monitoring.
    - Task Tracking.
    - Execution Metrics.
7. **Day 7 — GUI**
    - Main Dashboard.
    - Algorithm Selection.
    - Experiment Configuration.
    - Execution Monitoring.
8. **Day 8 — Visualization & Integration**
    - Performance Comparison.
    - Speedup وEfficiency.
    - Experiment History.
    - ربط الـ GUI بالـ Computational Engine.
9. **Day 9 — Testing & Benchmarking**
    - تشغيل التجارب بأحجام مختلفة.
    - اختبار Worker Failure.
    - مقارنة الأداء.
    - إصلاح المشاكل.
10. **Day 10 — Final Delivery**
    - CSV Export.
    - PDF Reports.
    - Final Report.
    - تجهيز Demo وعرض المشروع.

## **تقسيم الفريق**

| Member | Responsibility |
| --- | --- |
| 1 | K-Means Algorithms |
| 2 | Graph Processing |
| 3 | Monte Carlo Simulation + Visualization |
| 4 | Dask Engine + Scheduling + Fault Tolerance |
| 5 | GUI + Integration |
| 6 | Monitoring + Load Balancing + Chunck-Size |
| 7 | Core Architecture + Report |

---

# **حاجات مهمة لازم ناخد بالنا منها**

فيه شوية قرارات لو أخدناها من البداية هتوفر علينا وقت كبير.

**1. متستخدمش Scikit-learn لتنفيذ K-Means الأساسي.**

الملف واضح إن المطلوب Manual Implementation، وScikit-learn للتحقق فقط

**2. متقارنش Algorithms بنتائج غير متكافئة.**

لازم نفس Dataset ونفس Parameters ونفس شروط التجربة بين الـ Modes.

**3. متعتبرش إن Dask أسرع دائماً.**

ممكن Sequential يكون أسرع في البيانات الصغيرة بسبب الـ Scheduling وCommunication Overhead.

وده مش معناه إن Distributed فشل؛ ده معناه إن فيه تكلفة إضافية للتوزيع.

**4. متبدأش بالـ GUI.**

الأفضل نثبت إن الـ Algorithms والـ Execution Modes شغالين صح الأول، وبعد كده نربطهم بالـ GUI.

**5.** ابدأ بـ 2 أو 4 Workers

**6. الـ Testing والـ Final Report**

الملف عامل Sections باسم Testing and Correctness Requirements وFinal Report، لكنه مش موضح تفاصيل إضافية تحتهم في النسخة اللي عندنا. فلازم نرجع للدكتور لو فيه Rubric أو تعليمات منفصلة

---

# **نبدأ منين عملياً؟**

أنا مش عايزك تحفظ كل الكلام ده وخلاص. عايزك تفهم Distributed Processing من خلال تنفيذ المشروع نفسه.

وأقترح نمشي بالترتيب ده:

**Our Implementation Roadmap**

Recommended

1. **Environment Setup**
    
    نثبت Python وDask ونختبر أول Local Cluster.
    
2. **Understand Dask**
    
    نفهم Scheduler وWorkers وTasks وFutures وDashboard.
    
3. **Build First Algorithm**
    
    نبدأ بـ Monte Carlo أو K-Means، ونفهم الفرق بين Sequential وMultiprocessing وDistributed.
    
4. **Build the Remaining Algorithms**
    
    نطبق نفس الـ Architecture على باقي المشاكل.
    
5. **Advanced Features**
    
    Scheduling وLoad Balancing وFault Tolerance.
    
6. **GUI + Monitoring + Reports**
    
    نربط كل حاجة في تطبيق واحد.