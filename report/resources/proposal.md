# پیشنهاده پروژه کارشناسی

عنوان پروژه(فارسی):
شبیه‌سازی و بهینه‌سازی جایابی ایستگاه‌های پایه‌ی چندسطحی با یادگیری تقویتی

عنوان پروژه (لاتین):
Multi-level base stations positioning simulation and optimization using reinforcement learning

1ـ معرفی موضوع و بیان اهداف پروژه:
هدف اصلی در این پروژه، بهینه‌سازی رفتار جمعی ایستگاه‌های پایه متحرک و پرنده است. ایستگاه‌های پایه متحرک و پرنده نوع جدیدی از ایستگاه‌های پایه‌ی متحرک هستند که به عنوان بک‌هاول (رابط بین لبه و زیرساخت شبکه) عمل می‌کنند و هدف آن‌ها افزایش پوشش شبکه است. این ایستگاه‌ها بخشی از یک معماری بزرگتر به نام ایستگاه‌های پایه چندسطحی (MLBS) هستند که ایستگاه‌های ثابت، وسایل نقلیه و پرنده را ترکیب می‌کنند تا اتصال انعطاف‌پذیر، مقاوم و سازگاری را در شبکه‌های نسل بعدی (۵ و ۶) فراهم کنند. این فناوری به ویژه در سناریوهایی که دکل‌های ثابت ناکافی یا غیرعملی است، مانند مدیریت بحران (برای بازیابی سریع ارتباطات در مناطق آسیب‌دیده با استفاده از پهپادها)، مناطق روستایی و دورافتاده، سیستم‌های حمل‌ونقل هوشمند و رویدادهای عمومی بزرگ، حیاتی است.

تفاوت آن‌ها با ایستگاه‌های پایه‌ی ثابت (همانند دکل‌های مخابراتی) این است که در این عامل‌ها پویایی محیط به عنوان یک عامل در نظر گرفته می‌شود. بنابرین ایستگاه‌های متحرک باید به دنبال جایابی درون مسیرها باشند. از طرفی ایستگاه‌های پرنده به ایستگاه‌های متحرک متصل هستند. یک پیکربندی از این نوع شبکه، اتصال کابلی (Tethered) بین یک ایستگاه پایه پرنده (FBS) و یک ایستگاه پایه متحرک (VBS) است. این تنظیمات مزایای متعددی دارد:
    1. FBS می‌تواند برای ارائه پوشش وسیع‌تر به ارتفاع بالاتری برود.
    2. VBS روی زمین، منبع برق پایدار و اتصال بک‌هال را فراهم می‌کند.
این ساختار به ویژه برای کاربردهایی که نیاز به پوشش سریع، انعطاف‌پذیر و مقاوم دارند (مانند عملیات امداد و نجات، مناطق روستایی، یا رویدادهای موقت با تقاضای بالا مثل رویدادهای ورزشی) ایده‌آل است. نیاز است که این ایستگاه‌های پرنده با تغییر فاصله (شعاع)، تغییر زاویه و افزایش و کاهش ارتفاع، پوشش مناسبی ایجاد کنند.

در این پروژه ما قصد داریم، در یک توزیع مشخص از افراد در یک محیط دو بعدی (مثلا توزیع تصادفی یکنواخت)،  در این محیط چند عاملی، رفتار عامل‌ها را به نحوی هوشمند کنیم که بیشترین پوشش ممکن را در یک محیط ایجاد کنیم. البته پوشش دارای مختصاتی نظیر کمترین تعداد عامل‌ها برای پوشش ۹۰٪، ۹۵٪ و ۹۹٪، کمترین میزان جابجایی برای رسیدن به پوشش موردنظر، کمینه کردن مصرف توان، و موقعیت‌یابی برای رسیدن به این هدف است که مسئله را دارای ابعاد گسترده‌تری می‌کند. در این پروژه ما از الگوریتم‌های یادگیری تقویتی برای تصمیم‌گیری عامل‌ها بهره می‌بریم. در این روش، هر عامل با آزمون و خطا و دریافت پاداش از محیط (پوشش بیشتر)، به تدریج یاد می‌گیرد که چگونه در شرایط مختلف، بهترین تصمیم ممکن را بگیرد تا عملکرد کلی شبکه به حداکثر برسد.


2ـ روش انجام پروژه را به‌صورت کلی توضیح دهید.
به کمک ابزارهای موجود اولا یک محیط شبیه‌سازی را پیاده می‌کنیم که در آن، ورودی یک گراف (نقشه راه‌ها)، توزیع کاربران (مثلا تصادفی یکنواخت) و تعداد و نحوه‌ی اتصال FBSها به VBSها خواهد بود. سپس به کمک الگوریتم‌های یادگیری تقویتی، سعی در بهینه‌سازی رفتار هر عامل درون محیط را داریم.

کنش‌های گسسته
در ابتدا سعی خواهیم کرد با یک رزولوشن محدود مسئله را حل کنیم به نحوی که تعیین موقعیت برابر است با تعیین یک نقطه از نقاط نمونه‌برداری شده از گراف مسیر برای ٰVBS و یا قرار گرفتن در یک زاویه و شعاع از بین زاویه‌های تعریف شده برای FBS.

کنش‌های پیوسته
در ادامه سعی خواهیم کرد مسئله  را به صورت پیوسته حل کنیم و در آن حرکت پیوسته درون محیط را پیاده‌سازی کنیم به نحوی که هر عامل درمورد شدت و جهت حرکت هم تصمیم‌گیری کند.


3ـ آیا این پروژه و یا مشابه آن قبلاً انجام شده است؟ در صورت مثبت بودن جواب، تفاوت‌های این پروژه با پروژه‌های قبلی را بیان نمایید.
    1. Optimal UAV Placement and Communication (MatLab)
https://github.com/cekbote/optimal_uav_placement_and_communication
یافتن ارتفاع و فاصله‌ی بهینه FBS به نسبت رله و ایستگاه پایه‌ی مرکزی
    2. Intelligent Network Planning Tool (iNPT) for UAV-BS location optimization(python)
https://github.com/trimtechnologies/Intelligent-Network-Planning-Tool-for-UAVs
ابزار گرافیکی برای تعیین موقعیت و حرکت FBS غیرمتصل به VBS

تفاوت پروژه‌ی ما درنظر گرفتن ایستگاه‌های متحرک به‌جای ایستگاه مرکزی است. همچنین ایستگاه‌های پایه پرنده در پروژه‌های بالا غیرمتصل هستند در صورتی که در پروژه‌ی ما متصل هستند.







4ـ امکانات مورد نیاز جهت اجرای پروژه را ذکر نمایید.
ابزارهای یادگیری تقویتی و شبیه‌سازی شبکه‌های بیسیم. کارت گرافیک برای آموزش مدل‌های یادگیری تقویتی.

5ـ صورت مهمترین منابع و ماخذ مربوط به موضوع پیشنهادی را قید فرمائید.

- Mozaffari, Mohammad, et al. "A tutorial on UAVs for wireless networks: Applications, challenges, and open problems." IEEE communications surveys & tutorials 21.3 (2019): 2334-2360.
- Gronauer, Sven, and Klaus Diepold. "Multi-agent deep reinforcement learning: a survey." Artificial Intelligence Review 55.2 (2022): 895-943.
- Li, Changle, et al. "Vehicle-mounted base station for connected and autonomous vehicles: Opportunities and challenges." IEEE Wireless Communications 26.4 (2019): 30-36.
- Cicek, Cihan Tugrul, et al. "UAV base station location optimization for next generation wireless networks: Overview and future research directions." 2019 1st International Conference on Unmanned Vehicle Systems-Oman (UVS). IEEE, 2019.
- Sivalingam, Thushan, et al. "Positioning of multiple unmanned aerial vehicle base stations in future wireless network." 2020 IEEE 91st Vehicular Technology Conference (VTC2020-Spring). IEEE, 2020.
- Parvaresh, Nahid, and Burak Kantarci. "Deep Q-learning-enabled deployment of aerial base stations in the presence of mobile users." Proceedings of the 20th ACM International Symposium on Mobility Management and Wireless Access. 2022.




مقاله‌های دیگر:
- Rolly, Rinju Mariam, Pandy Malarvezhi, and Thomas D. Lagkas. "Unmanned aerial vehicles: Applications, techniques, and challenges as aerial base stations." International Journal of Distributed Sensor Networks 18.9 (2022): 15501329221123933.
- Veeraswamy Premkumar, Gowtham Raj, and Bryan Van Scoy. "Optimal positioning of unmanned aerial vehicle (uav) base stations using mixed-integer linear programming." Drones 9.1 (2025): 44.
- Rahman, Shams Ur, et al. "Dynamic Repositioning of Aerial Base Stations for Enhanced User Experience in 5G and Beyond." Sensors 23.16 (2023): 7098.
- Viet, Pham Q., and Daniel Romero. "Aerial base station placement: A tutorial introduction." IEEE communications magazine 60.5 (2022): 44-49.
- Zhang, Sitong, et al. "Dynamic redeployment of UAV base stations in large-scale and unreliable environments." Internet of Things 24 (2023): 100985.
- Alzenad, Mohamed, et al. "3-D placement of an unmanned aerial vehicle base station (UAV-BS) for energy-efficient maximal coverage." IEEE Wireless Communications Letters 6.4 (2017): 434-437.
- Ghanavi, Rozhina, et al. "Efficient 3D aerial base station placement considering users mobility by reinforcement learning." 2018 IEEE Wireless Communications and Networking Conference (WCNC). IEEE, 2018.