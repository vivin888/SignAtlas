# Sign-Language Dataset Augmentation, Long Videos & Hybrid Model Guide (Plain-English)

**Project Dataset:** [`FYP-DataSet-main/`](FYP-DataSet-main/) (`5,631` videos across `ISL`, `DGS`, `BSL`, `GSL`, `LSF`, `ASL_WLASL`)

---

## 1. What Is Augmentation (Image & Video)?

**Augmentation** means creating slightly altered copies of existing photos or videos during training so the AI learns to handle different rooms, cameras, and signing speeds instead of memorizing one recording setup.

- **Image Augmentation *(Frame-Level)*:** Editing lighting (brighter/darker), slight blur (webcam quality), slight zoom-in/zoom-out, or shifting the framing slightly left/right/up/down.
- **Video Augmentation *(Clip-Level)*:** Applying the **exact same lighting/zoom edit to every frame** of a clip (so the video doesn't flicker), plus time edits like playing slightly faster/slower (`0.8×–1.2×`), trimming extra start/end pauses, or simulating `15 FPS` vs. `30 FPS`.

### Important Rules for Sign Language
1. **Never flip right-hand videos horizontally** to fake `Right`-facing palms — flipping turns a right hand into a *left* hand facing inward, which breaks the palm label.
2. **Only augment the training set** — keep the test set 100% untouched real videos.
3. **Be realistic about tiny classes:** Making 20 brighter copies of the same `2` videos does **not** teach new handshapes or new signers. Augmentation improves camera/speed robustness, while real diversity must come from real clips or 3D geometry.

---

## 2. Python Libraries Cheat Sheet (One Clear Role Per Library)

| Python Library | Applied To | Unique Augmentation Role (Plain English) | Why It Helps Our Sign Dataset |
| :--- | :--- | :--- | :--- |
| **`Albumentations`** | **Image Frames (Synced Across Video)** | **Visual & Camera Appearance:** Lighting/brightness changes, camera grain/blur, slight zoom, and framing shifts — applied identically to every frame. | Simulates different rooms and webcams without making the video flicker. |
| **`OpenCV` (`cv2`)** | **Video Resolution & Frame Rate** | **Resolution & FPS Scaling:** Reading/writing `.mp4` frames, resizing resolution (`320×240` ↔ `702×702`), and resampling frame rate (`15 FPS` ↔ `30 FPS`). | Bridges the gap between low-res lab clips (`BSL`/`DGS`/`LSF`) and HD clips (`ISL`/`WLASL`). |
| **`FFmpeg` (`ffmpeg-python`)** | **Full Video Files** | **Speed, Trimming & Compression:** Playing clips faster/slower (`0.8×–1.2×`), cutting dead start/end pauses, and simulating web video compression. | Handles fast vs. slow signers and batch-trims thousands of `.mp4` files cleanly. |
| **`VidAug`** | **Video Timelines** | **Webcam Lag / Frame Glitches:** Randomly dropping or repeating frames along a clip. | Makes the model resilient to real-time webcam stutters and dropped frames. |
| **`TorchVision (v2)`** | **Live Training Batches** | **On-the-Fly Sub-Clip Slicing:** Picking random active frame windows live in memory during PyTorch training (zero extra `.mp4` files saved on disk). | Saves hard-drive space while giving the neural network fresh clip slices every epoch. |
| **`NumPy` + `SciPy`** | **3D Hand Skeletons** *(HaMeR / MediaPipe)* | **3D Pose & Joint Augmentation:** Gently tilting/rotating the 3D hand skeleton (`±45°` around the fingers) and adding tiny 3D joint-position noise. | Creates thousands of clean 3D training poses in seconds for rare palm tags. |

### Recommended 3-Library Combo for Our Project
1. **`Albumentations`** — Frame-consistent lighting, blur, zoom, and framing shifts.
2. **`FFmpeg` / `OpenCV`** — Clip speed, trimming, resolution, and FPS matching.
3. **`NumPy` + `SciPy`** — Safe 3D hand-skeleton angle & joint-noise augmentation.

---

## 3. Handling Long Videos When Accuracy Drops (Without Slicing Signs in Half)

Long sign videos lose accuracy if you average the entire clip into **one single guess**, because resting lap frames, fast transitions, and mid-sign wrist twists blur the pose together.

> **Why Fixed Time Cuts Don't Work:** If you chop a video into fixed blocks like `0–1s`, `1–2s`, `2–3s`, and the signer performs a sign from `0.7s` to `1.4s`, a blind clock cut will **slice right through the middle of the sign**.

**How We Handle Long Videos Cleanly:**
1. **Cut by Hand Speed, Not by the Clock *(Best Method)*:** Watch how fast the hand is moving — **fast travel** marks the boundary *between* signs, while **slowing down / holding steady** marks the **actual sign pose**. Cuts happen only during transitions, so a sign is never sliced in half regardless of whether it lasts `0.4s` or `2.5s`.
2. **Use *Overlapping* Sliding Windows (Never Hard Cuts):** Slide the window forward in small overlapping steps (`0.0–1.0s` → `0.2–1.2s` → `0.4–1.4s` → `0.6–1.6s`), so even if one window catches an edge, the next window captures the full sign right in its center. Repeated identical guesses (`Up, Up, Up → Down, Down`) are merged into one clean sequence (`Up → Down`).
3. **Frame-by-Frame Stability Filter:** Predict on every active frame, drop resting lap frames, smooth out 1–2 frame blurs, and only accept a palm tag when the hand holds that direction steadily for at least ~`0.25 seconds` (`6–8` frames).
4. **Stay Locked on the Main Signing Hand:** Prevent the helper hand from stealing focus during long two-handed sequences.

---

## 4. How Geometric + ML Work Together (Plain-English)

Geometric and ML do **different, complementary jobs** — not duplicate work:

- **Geometric Part *(The 3D Compass / Measurer)*:** Uses fixed 3D math on the HaMeR hand skeleton to measure the physical palm twist angle (`0°–360°`). It needs **zero training data** and acts as a physical safety net across all 8 directions.
- **ML Part *(The Experienced Judge / Corrector)*:** Takes the Geometric part's 3D measurements as input clues (*palm arrow, finger arrow, twist angle, thumb angle, wrist height*) and learns from real signers how arm tilt and camera angle shift borderline poses.
- **Final Prediction *(Weighted Confidence Blend — Not Simple Majority)*:** Both branches give a confidence score (`0%–100%`) to all 8 directions, and their scores are blended together. Geometry narrows the guess to physically valid neighbors, and ML breaks borderline ties cleanly.

---

## 5. Overcoming Imbalance When Rare Tags Are Very Small (`0–6` Videos)

Training weights alone cannot invent diversity from `0` or `2` videos. The practical order that works is:
1. **Pool languages together + rely on 3D Geometry** so rare directions still work physically even when a single language has `0` clips.
2. **Add real rare-tag diversity** (slicing steady start/end holds from rotating videos already on disk, or recording 15–20 short real clips for `ur`/`r`/`dr`).
3. **Clean duplicates (`205` copies) + apply fair training weights + test on balanced splits** so majority `Left`/`Down` clips never drown out rare tags or leak between train and test.
