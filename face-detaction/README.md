# تشخیص چهره با YOLOv8-Lite-S

این برنامه با UniFace و ONNX Runtime روی CPU، کادر چهره و پنج نقطهٔ چشم‌ها، بینی و گوشه‌های دهان را پیدا می‌کند. حالت وبکم علاوه بر کادر و نقاط، میزان اطمینان، تعداد چهره و FPS را نشان می‌دهد.

## نصب

از پوشهٔ `face-detaction` اجرا کنید. Python 3.11 یا 3.12 پیشنهاد می‌شود.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

در PowerShell از `.venv\Scripts\Activate.ps1` برای فعال‌کردن محیط استفاده کنید. روش جایگزین، نصب محیط همراه پروژه با Conda است.

```sh
conda env create -f environment.yml
conda activate yolo-face-webcam
```

## وبکم و فایل تصویر

```sh
python app.py
python app.py --camera 1 --width 640 --height 480 --no-mirror
python app.py --image /path/to/photo.jpg --output outputs/photo_faces.png
python app.py --image /path/to/photo.jpg --confidence 0.35
```

با **Q** یا **Esc** از پیش‌نمایش خارج شوید. در macOS، دسترسی دوربین را برای ترمینال یا Python در **System Settings > Privacy & Security > Camera** فعال کنید. پردازش فایل تصویر بدون وبکم و پنجره انجام می‌شود. نام خروجی پیش‌فرض `<input-stem>_faces.png` در کنار تصویر است. مسیر خود ورودی یا نام دیگری که به همان فایل اشاره کند برای خروجی پذیرفته نمی‌شود.

در macOS و Linux می‌توانید از `bash run_mac_linux.sh` و در Windows از `run_windows.bat` هم استفاده کنید. آرگومان‌های CLI به هر دو اجراکننده منتقل می‌شوند.

مدل ONNX در `models/` همراه سورس قرار دارد. اگر فایل موجود نباشد UniFace می‌تواند وزن مدل را بارگیری کند. برای آماده‌کردن کش پیش از اجرا، `python download_model.py` را بزنید. [مدل و API در UniFace](https://github.com/yakhyo/uniface)

## تست

```sh
python -m unittest discover -s tests -v
```

تست‌ها رسم پنج نقطه و ذخیرهٔ تصویر، حفاظت از فایل ورودی و آزادسازی دوربین هنگام شکست راه‌اندازی را پوشش می‌دهند. [بررسی مدل واقعی و تست‌های مخزن](../TESTING.md)
