---
title: SignAtlas — Multilingual Sign Dataset Explorer & Simulator
emoji: 🤟
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SignAtlas — Multilingual Sign Dataset Explorer & Concurrent SiGML Simulator

Interactive 6-language sign language dataset explorer (`ISL`, `BSL`, `DGS`, `GSL`, `LSF`, `ASL_WLASL`) with:
- **Strict 6-Module HamNoSys Filtering:** Handshape, Orientation (Palm), Finger Direction, Location, Movement (Single-Handed), and Two-Hand Movement.
- **Multi-Select Filters:** Filter simultaneously by multiple languages, modules, strict module tags, and handedness (`Single-Handed`, `Two-Handed Symmetric`, `Two-Handed Asymmetric`).
- **All-Words Directory:** Quick compact directory of all `1,426` unified sign words (`289` spanning all 5 core languages).
- **Concurrent Simulation Studio:** Select sign videos and play any **2 slots side-by-side**, running each **Real Sign Video** concurrently with its **Live 3D CWASA SiGML Avatar** and **SiGML XML viewer** (including Chrome 2026 server-side `lxml` + `h2s.xsl` XSLT support).

## Run Locally
```bash
pip install -r requirements.txt
python dataset_explorer.py
```
Then open `http://127.0.0.1:8765`.

## Hosting With Remote Videos (Hugging Face Spaces / Render)
Set the environment variable `VIDEO_BASE_URL` to your Hugging Face Dataset raw resolve base URL:
```text
VIDEO_BASE_URL=https://huggingface.co/datasets/<username>/FYP-DataSet-Videos/resolve/main
```
Local videos inside `FYP-DataSet-main/` are served automatically if present; otherwise `/video/...` streams from `VIDEO_BASE_URL`.
