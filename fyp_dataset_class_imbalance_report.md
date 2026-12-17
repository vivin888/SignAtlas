# Understanding Class Imbalance & Video Categorization in `FYP-DataSet-main` (Plain-English Guide)

**Dataset Covered:** [`FYP-DataSet-main/`](FYP-DataSet-main/) — **`5,631` Total Video Files** across **6 Sign Languages** (`ISL`, `DGS`, `BSL`, `GSL`, `LSF`, `ASL_WLASL`)  
**Target Feature:** All **8 HamNoSys Palm Directions** (`l`, `ul`, `u`, `ur`, `r`, `dr`, `d`, `dl`)

---

## 1. What Are the 8 Palm Directions & What Is "Class Imbalance"?

When a person performs a sign, their **main signing hand** (usually the right hand) can face in **8 possible directions**, spaced evenly around a circle like the 8 points of a compass:

| Short Tag | Full HamNoSys Tag | Plain-English Meaning (Which Way the Palm Faces) | How Comfortable for a Right Hand? |
| :---: | :---: | :--- | :--- |
| **`l`** | `hampalml` | **Left** (inward across the body) | Very natural, relaxed wrist |
| **`ul`** | `hampalmul` | **Up-Left** (diagonally up and inward) | Comfortable |
| **`u`** | `hampalmu` | **Up** (toward the ceiling / forward) | Comfortable |
| **`ur`** | `hampalmur` | **Up-Right** (diagonally up and outward) | **Very awkward wrist twist** |
| **`r`** | `hampalmr` | **Right** (twisted outward away from the body) | **Awkward wrist twist** |
| **`dr`** | `hampalmdr` | **Down-Right** (diagonally down and outward) | **Moderately awkward twist** |
| **`d`** | `hampalmd` | **Down** (toward the floor) | Very natural, relaxed wrist |
| **`dl`** | `hampalmdl` | **Down-Left** (diagonally down and inward) | Natural |

### What Does "Class Imbalance" Mean Simply?
Imagine preparing a student for an exam that tests **8 equally important topics**, but out of **3,369 practice questions**:
- **2,369 questions (70%)** come from just **2 easy topics** (`Left` and `Down`),
- **Only 6 questions total (0.18%)** cover `Up-Right` (`ur`) — and in some books (`DGS` and `GSL`), there are **zero** questions on `Up-Right` at all!

Naturally, an AI model trained on this dataset becomes very confident on `Left` and `Down`, while struggling to recognize rare directions like `Up-Right` (`ur`), `Right` (`r`), and `Down-Right` (`dr`) simply because it almost never sees examples of them.

---

## 2. Single-Direction Sign Breakdown Across Languages (From Attached Table)

Most sign-language classifiers learn cleanest from **Single-Tag (Single-Direction) Signs** — videos where the main hand holds **one steady palm direction** instead of twisting from one direction to another mid-sign.

Below is the exact breakdown of all **steady single-direction paired videos** currently inside `FYP-DataSet-main`:

| Language | Paired Single-Tag Videos (`N`) | `%` of All Paired Videos | `l` (Left) | `ul` (Up-Left) | `u` (Up) | `ur` (Up-Right) | `r` (Right) | `dr` (Down-Right) | `d` (Down) | `dl` (Down-Left) | Completely Missing Direction(s) | Biggest vs. Smallest Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ISL** *(Indian — manifest)* | **491** | 80.1% | 167 | 15 | 81 | **3** | **5** | **4** | 175 | 41 | None | **58 : 1** (`175 d` vs `3 ur`) |
| **DGS** *(German)* | **808** | 81.7% | 315 | 80 | 38 | **0** | **3** | 21 | 209 | 142 | **`hampalmur` (`0`)** | **Missing `ur`** (`315 l` vs `3 r`) |
| **BSL** *(British)* | **650** | 67.8% | 277 | **9** | 87 | **2** | **6** | 14 | 222 | 33 | None | **139 : 1** (`277 l` vs `2 ur`) |
| **GSL** *(Greek)* | **653** | 62.4% | 260 | 51 | 66 | **0** | 10 | 13 | 176 | 77 | **`hampalmur` (`0`)** | **Missing `ur`** (`260 l` vs `10 r`) |
| **LSF** *(French)* | **767** | 73.4% | 315 | 23 | 83 | **1** | 12 | 11 | 253 | 69 | None | **315 : 1** (`315 l` vs `1 ur`) |
| **Total (5 SiGML Languages)** | **3,369** | **72.8%** | **1,334** *(39.6%)* | **178** *(5.3%)* | **355** *(10.5%)* | **6** *(0.18%)* | **36** *(1.07%)* | **63** *(1.87%)* | **1,035** *(30.7%)* | **362** *(10.7%)* | **`ur` missing in 2 languages** | **222 : 1** (`1,334 l` vs `6 ur`) |
| **ASL_WLASL** *(American — no `.sigml`)* | **96** *(on disk)* / **500** *(table)* | — | 32 *(228)* | **0** | 32 *(129)* | **0** | **0** | **0** | 32 *(143)* | **0** | **5 missing (`ul, ur, r, dr, dl`)** | Only 3 basic tags exist |

### How to Read Every Column of This Table (Non-Technical Explanation)
1. **`Paired Single-Tag N`:** The number of videos in that language that have a matching `.sigml` sign-notation file **and** keep one steady palm direction on the main hand.
2. **`% of Paired`:** What share of the language's paired videos hold a single palm direction (`62%` to `82%`). The remaining `18%` to `38%` are **multi-direction signs** where the signer rotates their wrist mid-sign (for example, starting palm-up and flipping palm-down) or holds a halfway angle between two directions.
3. **Columns `l`, `ul`, `u`, `ur`, `r`, `dr`, `d`, `dl`:** How many videos belong to each of the 8 palm directions.
4. **`Completely Missing Direction(s)`:** Any palm direction with **zero** single-direction videos in that language (`hampalmur` has **0** in both German `DGS` and Greek `GSL`; American `ASL_WLASL` is missing **5 out of 8** directions).

---

## 3. Even Including Rotating (Multi-Direction) Signs, the Same Imbalance Remains

Even if we count **every paired video** (including signs that twist the wrist mid-motion, using their starting palm direction), the heavy skew barely changes:

| Language | All Valid Paired Videos | Common 5 Directions (`l, ul, u, d, dl`) | Rare 3 Right-Facing Directions (`ur, r, dr`) | `hampalmur` Count |
| :--- | :---: | :---: | :---: | :---: |
| **ISL** | 613 | **97.1%** (595) | **2.9%** (18) | **5** |
| **DGS** | 989 | **96.2%** (951) | **3.8%** (38) | **0** |
| **BSL** | 959 | **95.0%** (911) | **5.0%** (48) | **7** |
| **GSL** | 1,046 | **94.3%** (986) | **5.7%** (60) | **0** *(3 appear mid-rotation only)* |
| **LSF** | 1,045 | **94.9%** (992) | **5.1%** (53) | **6** |
| **ASL_WLASL** | 500 *(96 videos on disk)* | **100.0%** *(only `l, u, d`)* | **0.0%** (0) | **0** |

**Key Takeaway in One Sentence:**  
> Across the entire dataset, **94% to 97% of all signs belong to the 5 inward/up/down directions (`l, d, dl, u, ul`)**, while the **3 outward right-facing directions (`ur, r, dr`) together make up only 3% to 5%** — with **Up-Right (`hampalmur`) having just 6 steady single-direction videos across the entire world corpus!**

---

## 4. Why Does This Imbalance Happen? (3 Simple Reasons)

1. **Human Wrist Comfort (Natural Anatomy):**  
   Hold your right hand up in front of your chest. Letting your palm face **Left (`l`)** or **Down (`d`)** requires zero effort. Now try twisting your right wrist outward until your palm faces **Right (`r`)** or **Up-Right (`ur`)** — your forearm hits its physical twisting limit. Because it is uncomfortable to perform, real sign languages naturally use `l` and `d` all the time and rarely use `ur` or `r` on the right hand.
2. **The "Helper Hand" Illusion Inside `.sigml` Files:**  
   If someone searches the `.sigml` text files directly for the word `hampalmur` or `hampalmr`, they will find hundreds of matches (`34` `hampalmur` in `DGS`, `66` in `GSL`, and over `540` `hampalmr` tags across the dataset). **Why didn't those show up in our table?**  
   Because **around 80% of all `ur` and `r` tags inside `.sigml` files belong to the signer's *left helper hand* in two-handed signs!** For a *left* hand, facing Right (`r`) is simply facing inward (comfortable and relaxed), whereas our model tracks the **main signing hand**.
3. **Simplified 3-Tag Labeling in `ASL_WLASL`:**  
   Unlike the European and Indian subsets, `ASL_WLASL` has **no `.sigml` files at all**. Its spreadsheet labels were simplified into only **3 broad buckets — Left (`l`), Down (`d`), and Up (`u`)** — leaving all 4 diagonal angles (`ul, ur, dr, dl`) and Right (`r`) completely blank (`0`).

---

## 5. Language-by-Language Summary of Imbalance & Dataset Issues Found

### 1. Indian Sign Language (`ISL`)
- **Imbalance:** Has all 8 tags, but **69% of videos are just `Left` (`167`) or `Down` (`175`)**, while `ur` (`3`), `dr` (`4`), and `r` (`5`) have only **12 steady videos combined**.
- **Other Dataset Issues Found:**
  - `1` video (`Man.mp4`) is an empty, unreadable `0-byte` file.
  - `14` `.sigml` files are completely blank inside (no hand/palm instructions), and `5` of them were filled with a placeholder `hampalmd` (`Down`) label in the CSV spreadsheet.
  - Around `43%` of ISL videos were matched by English word name to an external British/Australian sign file, meaning the video and `.sigml` label sometimes show different hand poses.

### 2. German Sign Language (`DGS`)
- **Imbalance:** **Completely missing `hampalmur` (`0` videos)** on the main hand, and has **only `3` steady `hampalmr` (`Right`) videos** vs. `315` `Left` videos (**105-to-1 gap**).
- **Other Dataset Issues Found:**
  - The folder named `DGS/videos/` (`500` clips) actually has **no `.sigml` labels**; the `989` labeled German videos live inside `DGS/extra_videos/` (`761`) and `DGS/reference_videos/` (`228`).
  - `28` video files are exact duplicate copies saved under different word numbers.

### 3. British Sign Language (`BSL`)
- **Imbalance:** **70% of videos are `Left` (`277`) or `Down` (`222`)**, while steady `ur` has **only `2` videos**, `r` has **`6`**, and `ul` drops to **`9`** (**139-to-1 gap**).
- **Other Dataset Issues Found:**
  - `5` `.sigml` files are missing main-hand palm directions (including `1` file, `247_empty_a_1.sigml`, with an unclosed bracket that accidentally hides its `hampalmul` label).
  - Over `100` BSL signs use "in-between" halfway angles (e.g., halfway between Left and Down-Left), plus `20` duplicate video copies.

### 4. Greek Sign Language (`GSL`)
- **Imbalance:** Better spread across 7 directions than other languages, **but completely missing `hampalmur` (`0` videos) as a starting or steady palm direction** (`hampalmur` only appears briefly at the *end* of 3 wrist-twisting signs).
- **Other Dataset Issues Found:**
  - Highest rate of wrist-twisting and multi-word compound signs (`37.6%` of all Greek videos change palm direction mid-sign), plus `28` duplicate video copies.

### 5. French Sign Language (`LSF`)
- **Imbalance:** **Worst single-direction gap in the entire dataset (`315-to-1`)** — `315` `Left` and `253` `Down` videos vs. **only `1` steady `hampalmur` video**!
- **Other Dataset Issues Found:**
  - **`117` out of `1,045` videos (`11.2%`) are exact duplicate copies** of the same video saved under multiple French synonym names (for example, 4 separate files are identical copies of `REUSSIR`). If not filtered out, the exact same video can end up in both training and testing.

### 6. American Sign Language (`ASL_WLASL`)
- **Imbalance:** **Missing 5 out of 8 directions (`ul, ur, r, dr, dl = 0`)** and has **`0` `.sigml` files**. Only `96` of the `500` spreadsheet entries have matching `.mp4` videos in the folder (`32 Left`, `32 Down`, `32 Up`), while `272` other `.mp4` videos in the folder are unlinked to the label table, plus `12` duplicate video copies.

---

## 6. How This Imbalance Directly Affects Our Model

1. **Majority Pull ("Magnet Effect"):** When the model sees a borderline rare hand pose like `Up-Right` (`ur`) or `Down-Right` (`dr`), the massive weight of hundreds of `Up` (`u`) and `Down` (`d`) examples pulls the final guess one step over into the common neighbor. (That is why our model reaches **86% Within-45° accuracy** — landing right next door — while exact hits on `ur` and `r` remain low.)
2. **Impossible to Test Fairly Where Count = `0` or `1`:** With only `6` steady `ur` videos across 5 languages (`0` in German and Greek, `1` in French), splitting videos into separate training and testing sets leaves almost nothing to train on *or* test on.
3. **3-Tag vs. 8-Tag Conflict on `ASL_WLASL`:** When a signer in an American video actually holds their palm diagonally (`Down-Left`), our 8-direction model predicts `Down-Left` — which gets marked "wrong" only because the `ASL_WLASL` table rounded every diagonal sign into plain `Down` or `Left`.

---

## 7. Practical Way to Handle This Imbalance Now

| Approach | How It Works (In Plain English) | What It Gives Us Immediately |
| :--- | :--- | :--- |
| **Clean Up Duplicates & Use Fair Training Weights** | Remove the `205` duplicate video copies, fix the `14` blank ISL `.sigml` files and `0-byte` `Man.mp4`, and give rare directions higher priority weight during model training while capping excess `Left`/`Down` clips in benchmark splits. | Stops train/test leakage and prevents common `Left`/`Down` signs from overpowering rare directions. |

---

## 8. Complete Video Categorization Across `FYP-DataSet-main` (`5,631` Videos)

Across all **6 language folders**, there are **`5,631` total video files** on disk (**`5,426` unique videos** once the `205` exact duplicate copies are excluded). Below is how every video in the dataset breaks down across **7 clear categories**.

### 8.1 Category 1 — By Label & Usability Status (`5,631` Total Videos)

| Video Status Category | ISL | DGS | BSL | GSL | LSF | ASL_WLASL | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Valid Labeled Videos** *(paired with valid `.sigml` / CSV label)* | 612 | 989 | 959 | 1,046 | 1,045 | 96 | **4,747** *(84.3%)* |
| **Unlabeled / Unlinked Raw Videos** *(no `.sigml` or CSV row yet)* | 98 *(92 test + 6 `.MOV`)* | 502 *(500 `videos/` + 2 `ref`)* | 0 | 0 | 0 | 272 | **872** *(15.5%)* |
| **Defective / Missing-Tag Pairs** *(0-byte video or empty/broken `.sigml`)* | 7 *(1 `0B` `Man.mp4` + 6 empty `.sigml`)* | 0 | 5 | 0 | 0 | 0 | **12** *(0.2%)* |
| **Total Video Files on Disk** | **717** | **1,491** | **964** | **1,046** | **1,045** | **368** | **5,631** |
| *Exact Duplicate Video Copies Included Above* | *0* | *28* | *20* | *28* | *117* | *12* | ***205*** |

---

### 8.2 Category 2 — By Hand Usage: One-Handed vs. Two-Handed Signs *(Labeled Videos)*

| Hand Category | ISL (`613`) | DGS (`989`) | BSL (`964`) | GSL (`1,046`) | LSF (`1,045`) | ASL_WLASL (`500` table) | What It Means Simply |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **One-Handed Signs** | 304 *(49.6%)* | 431 *(43.6%)* | 402 *(41.7%)* | 406 *(38.8%)* | 382 *(36.6%)* | 267 *(53.4%)* | Only one hand signs — cleanest view with zero hand-on-hand overlap. |
| **Two-Handed Symmetric** *(both hands mirror each other)* | 191 *(31.2%)* | 398 *(40.2%)* | 463 *(48.0%)* | 579 *(55.4%)* | 418 *(40.0%)* | 191 *(38.2%)* | Both hands use the same handshape and move together or alternately. |
| **Two-Handed Asymmetric** *(main hand + different helper hand)* | 118 *(19.2%)* | 160 *(16.2%)* | 99 *(10.3%)* | 61 *(5.8%)* | 245 *(23.4%)* | 42 *(8.4%)* | Main hand moves against a stationary helper hand — tracker must stay locked onto the main hand. |

---

### 8.3 Category 3 — By Palm Behavior: Steady vs. Rotating vs. In-Between *(5 SiGML Languages, `N = 4,651` Valid)*

| Palm Behavior Category | ISL | DGS | BSL | GSL | LSF | Total | Plain-English Meaning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Steady Single-Palm** | 491 | 808 | 650 | 653 | 767 | **3,369** *(72.4%)* | Main hand keeps **one** steady palm direction throughout the sign. |
| **Dynamic Wrist-Rotating (`<hamreplace/>`)** | 105 | 165 | 209 | 278 | 254 | **1,011** *(21.7%)* | Signer twists the wrist from one palm direction to another mid-sign. |
| **Multi-Part Compound Signs** | 1 | 16 | 26 | 97 | 11 | **151** *(3.2%)* | Multi-part word signs where separate parts have different palm directions. |
| **Static Half-Step Blend (`<hambetween/>`)** | 16 | 0 | 74 | 18 | 13 | **121** *(2.6%)* | Steady pose held halfway (`22.5°`) between two neighboring directions. |

---

### 8.4 Category 4 — By Hand Movement, Body Contact & Signing Zone *(5 SiGML Languages, `N = 4,651` Valid)*

| Dimension | Sub-Category | Video Count | Share (`%`) | Why It Matters |
| :--- | :--- | :---: | :---: | :--- |
| **Movement Type** | Straight Linear Move | 2,589 | **55.7%** | Hand travels in a straight path (`up`, `down`, `out`, `left`, etc.). |
| | Curved / Combined Arc Path | 851 | **18.3%** | Hand follows an arc, wave, or combined path. |
| | In-Place Wrist Twist or Finger Wiggle | 664 | **14.3%** | Arm stays in place while wrist rotates or fingers move. |
| | Circular Motion | 402 | **8.6%** | Hand traces a circle. |
| | Pure Static Hold (No Motion) | 146 | **3.1%** | Hand holds a completely still pose. |
| **Contact & Overlap** | Physical Touch / Brush / Interlock | 2,100 | **45.1%** | Hand touches the face, body, or other hand (higher overlap/occlusion). |
| | Free Space (No Contact) | 1,411 | **30.3%** | Hand floats cleanly in open air (clearest 3D hand tracking). |
| | Close Proximity (`<hamclose/>`) | 1,146 | **24.6%** | Hand hovers near a body part without touching. |
| **Body Signing Zone** | Neck / Shoulders / Chest / Torso | 2,372 | **51.0%** | Standard central signing zone in front of the upper body. |
| | Head & Face *(chin, lips, cheek, forehead, ear)* | 1,109 | **23.8%** | High hand elevation near facial features. |
| | Neutral Signing Space | 807 | **17.3%** | Unanchored open space in front of the signer. |
| | Helper Hand / Arm Reference | 369 | **7.9%** | Main hand signs directly on or beside the other hand/wrist. |

---

### 8.5 Category 5 — By Recording Environment & Technical Video Quality

| Recording Group | Folders Included | Video Count | Resolution & Frame Rate | Visual Style |
| :--- | :--- | :---: | :--- | :--- |
| **1. Studio Square HD** | `ISL/videos/` | **711** `.mp4` | `702×702` @ `30 FPS` *(~2.5–4.5s)* | Uniform studio framing, consistent lighting & background. |
| **2. Raw Uncompressed Camera** | `ISL/raw_sign_videos/Data/` | **6** `.MOV` | `1920×1080` Full HD @ `25–30 FPS` | High-bitrate raw camera test recordings. |
| **3. Controlled Lab Dictionary** | `BSL/`, `GSL/`, `LSF/`, `DGS/extra_videos/` + `reference_videos/` | **4,046** `.mp4` | `320×240` / `320×180` / `384×360` @ `25 FPS` *(LSF mixes `15` & `25 FPS`)* | Controlled studio signers, compact low-resolution clips *(~1.5–4s)*. |
| **4. Multi-Signer Web / Wild Clips** | `DGS/videos/` (`500` SignDict) + `ASL_WLASL/videos/` (`368`) | **868** `.mp4` | `288×192` up to `1920×1080` @ `17–30 FPS` | Diverse real-world signers, varied cameras, clothing, and backgrounds. |

---

### 8.6 Category 6 — By Word / Vocabulary Type *(Where Word Metadata Exists)*
- **`ISL` (`717` videos):** Single-word everyday vocabulary (**`526`**), Multi-word phrases & synonym pairs (**`120`**), Numbers / ordinals / quantities (**`39`**), Alphabet letters `A–Z` (**`26`**), Raw camera test clips (**`6`**).
- **`BSL` (`964` videos, grammar-tagged):** Nouns (**`520`**), Verbs (**`219`**), Adjectives (**`174`**), Adverbs (**`38`**), Prepositions & Other (**`13`**).

---

### 8.7 Category 7 — Word-Level Cross-Language Grouping *(Same Word Across Different Sign Languages)*

Instead of keeping each language isolated, videos that mean the **same word or number** across **`ISL`, `BSL`, `DGS`, `GSL`, and `LSF`** are grouped together under one uniform naming format (`<word>__<LANGUAGE>__<video_file>`) with flexible search aliases (for example, typing **`1`**, **`one`**, or **`1 or one`** all return the exact same 5-language group via [`cross_language_similar_videos.json`](FYP-DataSet-main/cross_language_similar_videos.json) and [`search_similar_videos.py`](search_similar_videos.py)).

| Cross-Language Word Coverage | Number of Word Groups | What It Enables |
| :--- | :---: | :--- |
| **Present in ALL 5 Languages** (`ISL + BSL + DGS + GSL + LSF`) | **289 words** | Direct side-by-side comparison of the exact same word across all 5 sign languages *(e.g., `one`, `zero`, `accept`, `accident`, `water`, `mother`, `book`)*. |
| **Present in `4+` Languages** | **916 words** | Large shared multilingual core across European & Indian sign vocabularies. |
| **Present in `2+` Languages** | **1,021 words** | Broad cross-language lookup and synonym matching. |
| **Total Unified Word Groups** | **1,426 words** | Standardized naming and instant word/number lookup across the full dataset. |

**Example — Word-Level Grouping for `"1"` / `"one"` Across All 5 Languages:**

| Language | Original Video in `FYP-DataSet-main` | Palm Direction | Handshape | Standardized Grouped Name |
| :--- | :--- | :---: | :---: | :--- |
| **ISL** | `ISL/videos/1 or One.mp4` | `hampalmu` *(Up)* | `finger2` *(index)* | `one__ISL__1_or_One.mp4` |
| **BSL** | `BSL/videos/553_one_a_1.mp4` | `hampalmu` *(Up)* | `finger2` *(index)* | `one__BSL__553_one_a_1.mp4` |
| **DGS** | `DGS/extra_videos/611__NUM-EINER1A_q_1d.mp4` | `hampalml` *(Left)* | `fist` *(thumb)* | `one__DGS__611__NUM-EINER1A_q_1d.mp4` |
| **GSL** | `GSL/videos/611_1.mp4` | `hampalmu` *(Up)* | `finger2` *(index)* | `one__GSL__611_1.mp4` |
| **LSF** | `LSF/videos/611_NUM-UN.mp4` | `hampalml` *(Left)* | `fist` *(thumb)* | `one__LSF__611_NUM-UN.mp4` |

*(Grouping by word makes cross-language differences immediately visible: for example, `ISL`, `BSL`, and `GSL` all sign **"one"** with an upward index finger facing up, while `DGS` and `LSF` sign **"one"** with a thumb-up fist facing left.)*
