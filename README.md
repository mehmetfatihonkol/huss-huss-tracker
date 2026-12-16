# Huss Huss Tracker 🫳💥

[![CI](https://github.com/mehmetfatihonkol/huss-huss-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetfatihonkol/huss-huss-tracker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Flick a hand, whip both arms to one side or hit a full **dab** at your webcam, and a **HUSS** pops on screen with a "huss" sound. Put your fingertips together and pull your hands apart to open a filtered **frame** between them. Python, MediaPipe and OpenCV, live at ~30 FPS on a laptop.

<p align="center"><img src="assets/demo.gif" width="560" alt="Body and finger tracking: both hands go up and the hand skeletons lock on."></p>

> 🇹🇷 Türkçe açıklama aşağıda. Bu repo, [@thefatihonkol](https://www.instagram.com/thefatihonkol/) Instagram videosundaki "HUSS dedektörü"nün kodu.

## Quick start

```bash
git clone https://github.com/mehmetfatihonkol/huss-huss-tracker.git
cd huss-huss-tracker
pip install -r requirements.txt
python run.py
```

On Windows you can also just double-click **`run.bat`**: it creates a virtual environment, installs the packages and starts the app.

The first start downloads the MediaPipe pose model (~9 MB) and hand model (~8 MB) into `models/`. After that it runs offline. Sit or stand so your shoulders and hands are in the frame.

## Gestures

| Gesture | How | Result |
|---|---|---|
| **Flick** (easy mode) | Snap one hand quickly in any direction. A short move is enough, and only your shoulders and that hand need to be visible, so it works sitting at a laptop. | **HUSS** + sound |
| **Half dab** | Whip both arms to the same side | **HUSS** + sound |
| **Dab** | One arm straight and raised diagonally, the other forearm across your face | Big **HUSS!**, particle burst, colour flash |
| Slow dab | Right pose, too slow | **DAHA HIZLI!** ("faster!") |
| **Frame** | Touch both thumbs and both index fingertips together, wait for the glowing dot, then pull your hands apart. Touch again or drop your hands to close it. | A window between your four fingertips. Each opening switches the look: **thermal → kaleidoscope → thermal** … |

Quick HUSSes in a row build up a **KOMBO** counter. While the frame is open, flicks are muted so moving your hands doesn't spam HUSS.

## How it works

1. **Camera:** frames are grabbed on their own thread (MJPG first, the fastest camera mode is probed once and saved to `models/camera.json`), so the picture never waits for the model.
2. **Pose:** MediaPipe Pose Landmarker runs on a downscaled copy in a second thread and returns 33 body landmarks.
3. **Body coordinates:** landmarks are converted so that **1 unit = your shoulder width**, centred between the shoulders (`geometry.py`). All speeds are in shoulder widths per second, so sitting closer, standing further away or walking doesn't change the thresholds.
4. **Gestures** (`gestures.py`): a short wrist history (~0.45 s) gives speed and travel.
   - *Dab:* elbow angle ≥ 135° on the straight arm, raised 0–85°, and the other forearm within reach of the face.
   - *Half dab:* both wrists travel the same way fast enough.
   - *Flick:* one wrist moves fast and far enough on its own.
   - A dab wins over a half dab, a half dab wins over a flick, and only motion **after** the last HUSS can fire the next one, so one move never counts twice.
5. **Hands and frame** (`hands.py`, `frame_fx.py`): MediaPipe Hand Landmarker gives 21 points per hand. Fingertips touching "arms" the frame, pulling apart opens it, and the four fingertips become the corners of a quad. The filter is applied only inside that quad.
6. **Effects** (`effects.py`, `hud.py`, `text.py`): pop-up text, particles and the HUD are drawn with OpenCV; labels are rendered once with Pillow (for Turkish characters) and cached.

## Usage

```bash
python run.py [options]
```

| Option | Default | What it does |
|---|---|---|
| `--flick-speed` / `--flick-distance` | 2.0 / 0.3 | Flick thresholds. Lower = easier HUSS, e.g. `--flick-speed 1.4 --flick-distance 0.22` |
| `--dab-speed` | 1.8 | How fast a dab must be |
| `--sweep-speed` / `--sweep-distance` | 1.5 / 0.3 | Half-dab thresholds |
| `--no-flick` | | Hard mode: only dabs and half dabs count |
| `--no-frame` | | Turn off the frame (no hand model, less CPU) |
| `--model lite\|full\|heavy` | full | Pose model size: lite is fastest |
| `--camera 1` | 0 | Use another camera |
| `--exposure -5` | | Fixed exposure: fixes low FPS in a dim room (picture gets darker) |
| `--probe-camera` | | Re-test camera modes for the fastest one |
| `--mute`, `--no-mirror`, `--debug`, `--verbose` | | Start muted, don't mirror, show sweep numbers, show library logs |

Click the window once, then:

| Key | Action |
|---|---|
| `r` | Start / stop recording → `recordings/` (video only, no sound) |
| `m` | Sound on / off |
| `d` | Details: FPS, camera rate, model time |
| `k` | The camera driver's own settings (auto exposure, low light compensation) |
| `q` / `Esc` | Quit |

## Sounds

Every HUSS plays the next `.wav` / `.ogg` file in `sounds/`, in name order. Drop in your own short clips (0.2–0.4 s works best). If the folder is empty, a whispered "huss" is generated so the app still makes noise.

## Troubleshooting

- **Camera doesn't open:** close Zoom/Teams/browser tabs that use it. On Windows, allow desktop apps under *Settings → Privacy & security → Camera*. Try `--camera 1`.
- **Low FPS:** press `d`. If the camera rate is under ~25, it's almost always light: laptop webcams lengthen exposure in a dim room. Add light, press `k` and turn off *Low light compensation*, or use `--exposure -5`. If the model time is the problem, use `--model lite`.
- **HUSS fires by itself / too hard to trigger:** raise or lower `--flick-speed` and `--flick-distance`.
- **Dab doesn't count:** step back so both arms are in frame.

## Project structure

```
huss-huss-tracker/
├── huss_tracker/
│   ├── pose.py        # camera (threaded, mode probing) + MediaPipe Pose, model download
│   ├── geometry.py    # landmarks → shoulder-width body coordinates
│   ├── gestures.py    # dab / half dab / flick detection
│   ├── hands.py       # MediaPipe Hands + fingertip frame gesture
│   ├── frame_fx.py    # filters inside the frame (thermal, kaleidoscope, …)
│   ├── effects.py     # HUSS pop-ups, particles, flash, banners
│   ├── hud.py         # skeleton, panel, speed meter
│   ├── text.py        # cached TrueType text (Turkish characters)
│   ├── audio.py       # non-blocking sound on Windows / macOS / Linux
│   └── app.py         # main loop, keys, recording
├── sounds/            # your .wav files
├── tests/             # camera-free tests with synthetic poses
├── assets/demo.gif
├── run.py             # start here
└── run.bat            # Windows one-click start
```

More frame looks (portal, psychedelic, glass, neon, pixel, negative, rainbow) are already in `frame_fx.py`: add them to the `FILTERS` list to cycle through them.

## Development

```bash
pip install -r requirements.txt pytest ruff
pytest
ruff check .
```

The tests feed synthetic poses and hands (dabs, sweeps, jitter, walking, lost tracking, threaded slow model) through the detectors and the main loop, so they run without a camera. CI runs them on Python 3.10, 3.11 and 3.12.

## Credits

Inspired by [zoe.overflow](https://www.instagram.com/zoe.overflow/)'s "huss huss" dab-tracking reel ([zoeRam1/husshuss](https://github.com/zoeRam1/husshuss)). This is an independent rewrite with its own detection, effects and the fingertip frame.

---

## 🇹🇷 Türkçe

Webcam'e elini savur, iki kolunu bir yana savur ya da **dab** at: ekranda **HUSS** patlasın ve "huss" sesi çalsın. Parmak uçlarını birleştirip ellerini ayırınca da aralarında filtreli bir **çerçeve** açılıyor. Python, MediaPipe ve OpenCV ile, laptopta canlı ~30 FPS.

**Kurulum ve çalıştırma:** `pip install -r requirements.txt` → `python run.py`. Windows'ta `run.bat`'a çift tıklaman da yeterli. İlk açılışta poz ve el modelleri (~17 MB) bir kere iner, sonra internet gerekmez.

**Hareketler:**
- **El savurma:** Bir elini hızlıca herhangi bir yöne savur. Laptop başında otururken de çalışır.
- **Yarım dab:** İki kolu birlikte aynı yöne savur.
- **Dab:** Bir kol çapraz yukarı düz, diğer kolun önkolu yüzünün önünde. Büyük **HUSS!**, parçacık patlaması ve renk flaşı.
- **Çerçeve:** İki başparmak ve iki işaret parmağının ucunu birleştir, parlayan nokta çıkınca ellerini ayır. İlk açılışta termal, sonra kaleydoskop gelir. Kapatmak için parmak uçlarını tekrar birleştir ya da ellerini indir.

**Nasıl çalışıyor?** MediaPipe vücuttaki 33 noktayı buluyor. Bu noktalar omuz genişliğine göre ölçekleniyor, böylece kameraya yakın ya da uzak durmak sonucu değiştirmiyor. Bileklerin son ~0,45 saniyedeki hızına ve aldığı yola bakılarak dab, yarım dab ve el savurma ayırt ediliyor. Bir hareket hiçbir zaman iki kere sayılmıyor. El modeli parmak başına 21 nokta veriyor; dört parmak ucu çerçevenin köşeleri oluyor ve filtre sadece çerçevenin içine uygulanıyor.

**Tuşlar:** `R` kayıt, `M` ses, `D` detay (FPS), `K` kamera ayarları, `Q` çıkış.

**Ayarlar:** HUSS zor çıkıyorsa `python run.py --flick-speed 1.4 --flick-distance 0.22`, kendiliğinden çıkıyorsa sayıları büyüt. Sadece gerçek dab'ler saysın istersen `--no-flick`.

**FPS düşükse:** `D`'ye bas. Kamera hızı 25'in altındaysa sebep neredeyse her zaman ışık. Odayı aydınlat, `K` ile "Low light compensation"ı kapat ya da `--exposure -5` kullan.

**Ses:** `sounds/` klasörüne kendi kısa `.wav` dosyalarını at, her HUSS'ta sırayla çalarlar.

## License

[MIT](LICENSE)
