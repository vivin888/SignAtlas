# SignAtlas — Multilingual Sign Dataset Explorer & Concurrent SiGML Simulator

Interactive 5-language sign language dataset explorer (`ISL`, `BSL`, `DGS`, `GSL`, `LSF`) with all sign videos and `.sigml` files included and linked out of the box:
- **Strict 6-Module HamNoSys Filtering:** Handshape, Orientation (Palm), Finger Direction, Location, Movement (Single-Handed), and Two-Hand Movement.
- **Multi-Select Filters:** Filter simultaneously by multiple languages, modules, strict module tags, and handedness (`Single-Handed`, `Two-Handed Symmetric`, `Two-Handed Asymmetric`).
- **All-Words Directory:** Quick compact directory of all `1,420` unified sign words (`289` spanning all 5 languages).
- **Concurrent Simulation Studio:** Select sign videos and play any **2 slots side-by-side**, running each **Real Sign Video** concurrently with its **Live 3D CWASA SiGML Avatar** and **SiGML XML viewer** (including Chrome 2026 server-side `lxml` + `h2s.xsl` XSLT support).

## Run Locally
```bash
pip install -r requirements.txt
python dataset_explorer.py
```
Then open `http://127.0.0.1:8765`.
