"""
SignAtlas — Professional Multilingual Sign Dataset Explorer & Concurrent SiGML Simulation Studio.

Features:
  1. Generalized across all 6 strict HamNoSys modules:
       - Handshape, Orientation (Palm), Finger Direction, Location,
         Movement (Single-Handed), Two-Hand Movement
  2. Top "All Words" icon: compact searchable directory of all 1,426 sign words.
  3. Single-Handed & Two-Handed (Symmetric / Asymmetric) filtering.
  4. Dynamic Module -> Strict Module-Tag filtering.
  5. Top "Simulate" icon: select sign videos, pick any 2 at a time (Slot A & Slot B),
     and play Real Sign Video + Live UEA vhg2026 CWASA 3D SiGML Avatar concurrently.
  6. Built-in same-origin CWASA proxy (fixes animgencwa.wasm CORS/404) & automatic
     H.264 browser transcoding cache for FMP4/MPEG-4 videos (fixes BSL black screens).

Run:
  python dataset_explorer.py
"""

import argparse
import csv
import hashlib
import io
import json
import mimetypes
import os
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import lxml.etree as LET
try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_EXE = None

from search_similar_videos import DATASET_DIR, filter_videos, load_index

INDEX_CACHE = None
_H2S_XSLT = None
_H2S_LOCK = threading.Lock()


def get_h2s_xslt():
    """Loads & caches UEA's official vhg2026 h2s.xsl stylesheet for server-side H-SiGML -> G-SiGML XSLT."""
    global _H2S_XSLT
    if _H2S_XSLT is not None:
        return _H2S_XSLT
    with _H2S_LOCK:
        if _H2S_XSLT is not None:
            return _H2S_XSLT
        xsl_path, _ = fetch_uea_jas_asset("cwa/h2s.xsl")
        if not xsl_path:
            raise RuntimeError("Could not download UEA cwa/h2s.xsl")
        xsl_doc = LET.parse(xsl_path)
        _H2S_XSLT = LET.XSLT(xsl_doc)
        return _H2S_XSLT

UEA_JAS_BASE = "https://vhg.cmp.uea.ac.uk/tech/jas/vhg2026/"
CWA_CACHE_DIR = os.path.join(tempfile.gettempdir(), "signatlas_cwa_cache")
H264_CACHE_DIR = os.path.join(tempfile.gettempdir(), "signatlas_h264_cache")
os.makedirs(CWA_CACHE_DIR, exist_ok=True)
os.makedirs(H264_CACHE_DIR, exist_ok=True)

_TRANSCODE_LOCKS = {}
_TRANSCODE_GLOBAL_LOCK = threading.Lock()
_CWA_LOCK = threading.Lock()


def ensure_browser_playable_video(full_path):
    """If an .mp4/.mov uses FMP4/mp4v or QuickTime container (unplayable in Chrome/Edge), transcode once to H.264 & cache."""
    if not FFMPEG_EXE or not full_path.lower().endswith((".mp4", ".mov")):
        return full_path
    if os.path.getsize(full_path) == 0:
        return full_path

    # Always transcode .mov to browser-friendly H.264 .mp4; for .mp4 sniff codec via OpenCV (<3ms)
    if full_path.lower().endswith(".mp4"):
        cap = cv2.VideoCapture(full_path)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)) if cap.isOpened() else 0
        cap.release()
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
        if codec in {"avc1", "h264", "x264", "h265", "hev1", "vp09", "vp08", "av01"}:
            return full_path

    key = hashlib.md5(f"{full_path}:{os.path.getmtime(full_path)}".encode("utf-8")).hexdigest()
    cached = os.path.join(H264_CACHE_DIR, f"{key}.mp4")
    if os.path.exists(cached) and os.path.getsize(cached) > 0:
        return cached

    with _TRANSCODE_GLOBAL_LOCK:
        lock = _TRANSCODE_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if os.path.exists(cached) and os.path.getsize(cached) > 0:
            return cached
        tmp_out = cached + ".tmp.mp4"
        cmd = [
            FFMPEG_EXE, "-y", "-loglevel", "error",
            "-i", full_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            tmp_out,
        ]
        try:
            subprocess.run(cmd, check=True, timeout=30)
            os.replace(tmp_out, cached)
            return cached
        except Exception:
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            return full_path


def fetch_uea_jas_asset(subpath):
    """Proxies and caches UEA vhg2026 CWASA assets locally (same-origin, zero CORS/WASM issues)."""
    clean_sub = subpath.lstrip("/").replace("\\", "/")
    if ".." in clean_sub:
        return None, None
    local_file = os.path.join(CWA_CACHE_DIR, clean_sub.replace("/", os.sep))
    if not os.path.isfile(local_file):
        with _CWA_LOCK:
            if not os.path.isfile(local_file):
                os.makedirs(os.path.dirname(local_file), exist_ok=True)
                remote_url = UEA_JAS_BASE + urllib.parse.quote(clean_sub, safe="/:@!$&'()*+,;=-._~")
                req = urllib.request.Request(remote_url, headers={"User-Agent": "Mozilla/5.0"})
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        data = resp.read()
                    tmp = local_file + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.replace(tmp, local_file)
                except Exception:
                    return None, None

    if clean_sub.endswith(".wasm"):
        ctype = "application/wasm"
    elif clean_sub.endswith(".js"):
        ctype = "application/javascript; charset=utf-8"
    elif clean_sub.endswith(".css"):
        ctype = "text/css; charset=utf-8"
    elif clean_sub.endswith(".json"):
        ctype = "application/json; charset=utf-8"
    else:
        ctype = mimetypes.guess_type(local_file)[0] or "application/octet-stream"
    return local_file, ctype


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SignAtlas — Multilingual Sign Dataset Explorer &amp; Simulator</title>
<script>
  // Chrome 2026 removed native XSLTProcessor; polyfill it using our local Python lxml + UEA h2s.xsl endpoint
  if (typeof window.XSLTProcessor === 'undefined') {
    window.XSLTProcessor = function() {};
    window.XSLTProcessor.prototype.importStylesheet = function() {};
    window.XSLTProcessor.prototype.setParameter = function() {};
    window.XSLTProcessor.prototype.transformToDocument = function(xmlDoc) {
      const xmlStr = new XMLSerializer().serializeToString(xmlDoc);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/xslt', false);
      xhr.setRequestHeader('Content-Type', 'application/xml; charset=utf-8');
      xhr.send(xmlStr);
      if (xhr.status !== 200) throw new Error('Server XSLT failed: ' + xhr.status);
      return new DOMParser().parseFromString(xhr.responseText, 'application/xml');
    };
  }
</script>
<link rel="stylesheet" href="https://vhg.cmp.uea.ac.uk/tech/jas/vhg2026/cwa/cwasa.css" />
<script src="https://vhg.cmp.uea.ac.uk/tech/jas/vhg2026/cwa/allcsa.js"></script>
<style>
  :root {
    --bg: #f4f6fb;
    --surface: #ffffff;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-dark: #1d4ed8;
    --primary-soft: #eff6ff;
    --indigo: #4f46e5;
    --green-bg: #ecfdf5;
    --green-tx: #047857;
    --amber-bg: #fffbeb;
    --amber-tx: #b45309;
    --purple-bg: #f5f3ff;
    --purple-tx: #6d28d9;
    --rose-bg: #fff1f2;
    --rose-tx: #be123c;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    --shadow-lg: 0 14px 32px rgba(15, 23, 42, 0.09);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }

  /* Top Navigation Bar */
  .navbar {
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 40;
  }
  .nav-inner {
    max-width: 1540px;
    margin: 0 auto;
    padding: 14px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    cursor: pointer;
  }
  .brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    color: #fff;
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 1rem;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
  }
  .brand-text strong { display: block; font-size: 1.08rem; letter-spacing: -0.02em; }
  .brand-text small { display: block; font-size: 0.76rem; color: var(--muted); }

  .nav-actions { display: flex; align-items: center; gap: 12px; }
  .icon-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 16px;
    border-radius: 10px;
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text);
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .icon-btn:hover { background: #f8fafc; border-color: #94a3b8; }
  .icon-btn.active {
    background: var(--primary-soft);
    border-color: var(--primary);
    color: var(--primary-dark);
  }
  .icon-btn.simulate-btn {
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    border-color: transparent;
    color: #fff;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.26);
  }
  .icon-btn.simulate-btn:hover { opacity: 0.94; transform: translateY(-1px); }
  .pill-count {
    background: rgba(255, 255, 255, 0.24);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
  }
  .icon-btn:not(.simulate-btn) .pill-count {
    background: #e2e8f0;
    color: #334155;
  }

  /* Main Container */
  .container {
    max-width: 1540px;
    margin: 0 auto;
    padding: 28px 32px 80px 32px;
  }

  /* Filter Panel */
  .filter-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 24px;
    box-shadow: var(--shadow);
    margin-bottom: 26px;
  }
  .filter-row {
    display: grid;
    grid-template-columns: 1.6fr 1fr 1fr 1.1fr;
    gap: 16px;
    align-items: end;
  }
  @media (max-width: 1024px) {
    .filter-row { grid-template-columns: 1fr 1fr; }
  }
  .field label {
    display: block;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 6px;
  }
  input[type="text"], select {
    width: 100%;
    padding: 10px 14px;
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    background: #fff;
    color: var(--text);
    font-size: 0.92rem;
    outline: none;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  input[type="text"]:focus, select:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
  }
  /* Multi-Select Checkbox Dropdown */
  .ms-wrap { position: relative; width: 100%; }
  .ms-btn {
    width: 100%;
    padding: 10px 14px;
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    background: #fff;
    color: var(--text);
    font-size: 0.92rem;
    text-align: left;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .ms-btn:hover { border-color: #94a3b8; }
  .ms-btn.open { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }
  .ms-btn:disabled { background: #f1f5f9; color: #94a3b8; cursor: not-allowed; }
  .ms-btn-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .ms-menu {
    display: none;
    position: absolute;
    top: calc(100% + 6px);
    left: 0;
    right: 0;
    background: #fff;
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    box-shadow: var(--shadow-lg);
    z-index: 60;
    max-height: 290px;
    overflow-y: auto;
    padding: 6px;
  }
  .ms-menu.open { display: block; }
  .ms-menu-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 8px 6px 8px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 4px;
    font-size: 0.74rem;
    color: var(--muted);
  }
  .ms-clear {
    background: none;
    border: none;
    color: var(--primary);
    font-size: 0.74rem;
    font-weight: 700;
    cursor: pointer;
    padding: 0;
  }
  .ms-group-lbl {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--primary-dark);
    padding: 6px 8px 3px 8px;
    background: #f8fafc;
    border-radius: 5px;
    margin-top: 4px;
  }
  .ms-opt {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 8px;
    border-radius: 6px;
    font-size: 0.85rem;
    cursor: pointer;
    user-select: none;
  }
  .ms-opt:hover { background: #f1f5f9; }
  .ms-opt input { margin: 0; accent-color: var(--primary); cursor: pointer; }
  .filter-subrow {
    margin-top: 16px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .seg-group {
    display: inline-flex;
    background: #f1f5f9;
    padding: 4px;
    border-radius: 10px;
    gap: 3px;
  }
  .seg-btn {
    border: none;
    background: transparent;
    padding: 7px 14px;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .seg-btn.active {
    background: #ffffff;
    color: var(--primary-dark);
    box-shadow: var(--shadow-sm);
  }
  .meta-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  .meta-controls label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    color: #334155;
    font-weight: 500;
  }
  .btn-sm {
    padding: 7px 14px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: #fff;
    color: var(--text);
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn-sm:hover { background: #f1f5f9; }
  .btn-sm.primary { background: var(--primary); border-color: var(--primary); color: #fff; }
  .btn-sm.primary:hover { background: var(--primary-dark); }

  /* Status Strip */
  .status-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
    font-size: 0.9rem;
    color: var(--muted);
  }
  .status-strip b { color: var(--text); }

  /* Word Groups & Cards */
  .group { margin-bottom: 34px; }
  .group-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .group-head h2 {
    margin: 0;
    font-size: 1.18rem;
    font-weight: 700;
    text-transform: capitalize;
  }
  .group-head span { font-size: 0.85rem; color: var(--muted); }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
    gap: 20px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
  }
  .card:hover { transform: translateY(-2px); box-shadow: var(--shadow); }
  .card.selected {
    border-color: var(--primary);
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.22), var(--shadow);
  }
  .card video {
    width: 100%;
    height: 195px;
    background: #0f172a;
    object-fit: contain;
  }
  .card-body {
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex: 1;
  }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; }
  .tag {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
  }
  .t-lang { background: var(--primary-soft); color: var(--primary-dark); }
  .t-one { background: var(--green-bg); color: var(--green-tx); }
  .t-sym { background: var(--amber-bg); color: var(--amber-tx); }
  .t-asym { background: var(--purple-bg); color: var(--purple-tx); }
  .t-warn { background: var(--rose-bg); color: var(--rose-tx); }
  .t-aug { background: #e0f2fe; color: #0369a1; }

  .card-title {
    font-weight: 700;
    font-size: 0.96rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .card-mod-tags {
    font-size: 0.78rem;
    color: var(--muted);
    min-height: 20px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .card-foot {
    margin-top: auto;
    padding-top: 10px;
    border-top: 1px solid #f1f5f9;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .select-btn {
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: #fff;
    color: #334155;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
  }
  .select-btn.on {
    background: var(--primary);
    border-color: var(--primary);
    color: #fff;
  }
  .link-btn {
    background: none;
    border: none;
    color: var(--primary);
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    padding: 0;
  }
  .link-btn:hover { text-decoration: underline; }

  /* Words Compact Modal */
  dialog {
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: var(--shadow-lg);
    padding: 0;
    width: min(980px, 94vw);
    max-height: 86vh;
    overflow: hidden;
  }
  dialog::backdrop { background: rgba(15, 23, 42, 0.5); backdrop-filter: blur(3px); }
  .modal-head {
    padding: 16px 22px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: #f8fafc;
  }
  .modal-body {
    padding: 18px 22px;
    overflow-y: auto;
    max-height: 70vh;
  }
  .words-chips { display: flex; flex-wrap: wrap; gap: 7px; }
  .wchip {
    padding: 5px 10px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: #fff;
    font-size: 0.78rem;
    color: var(--text);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .wchip:hover { border-color: var(--primary); background: var(--primary-soft); color: var(--primary-dark); }
  .wchip em {
    font-style: normal;
    font-size: 0.68rem;
    color: var(--muted);
    background: #f1f5f9;
    padding: 0 5px;
    border-radius: 999px;
  }

  /* ==================== SIMULATE STUDIO ==================== */
  .hidden { display: none !important; }
  .sim-header-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 26px;
    box-shadow: var(--shadow);
    margin-bottom: 24px;
  }
  .sim-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 16px;
  }
  .sim-top h2 { margin: 0 0 4px 0; font-size: 1.28rem; letter-spacing: -0.02em; }
  .sim-top p { margin: 0; font-size: 0.88rem; color: var(--muted); }
  .sim-toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }

  .sim-queue-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .sim-queue { display: flex; flex-wrap: wrap; gap: 10px; }
  .q-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 12px;
    border-radius: 10px;
    border: 1px solid var(--border-strong);
    background: #f8fafc;
    font-size: 0.84rem;
    font-weight: 600;
  }
  .q-item.slot-a { border-color: #2563eb; background: #eff6ff; color: #1d4ed8; }
  .q-item.slot-b { border-color: #7c3aed; background: #f5f3ff; color: #6d28d9; }
  .slot-btn {
    border: 1px solid var(--border-strong);
    background: #fff;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 0.72rem;
    font-weight: 700;
    cursor: pointer;
  }
  .slot-btn:hover { background: #e2e8f0; }

  .sim-stage {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
  @media (max-width: 1180px) {
    .sim-stage { grid-template-columns: 1fr; }
  }
  .sim-slot {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
  }
  .sim-slot-head {
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #fafcff;
  }
  .slot-id-wrap { display: flex; align-items: center; gap: 10px; }
  .slot-id-wrap strong { font-size: 1.02rem; }

  .sim-media {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    padding: 18px;
    background: #0f172a;
  }
  .media-box {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .media-label {
    padding: 8px 12px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.85);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .media-box video {
    width: 100%;
    height: 340px;
    object-fit: contain;
    background: #000;
  }
  .avatar-wrap {
    width: 100%;
    height: 340px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #cbd5e1;
    overflow: hidden;
    position: relative;
  }
  .avatar-wrap .CWASAAvatar {
    width: 100% !important;
    height: 340px !important;
  }
  .sim-sigml-panel {
    background: #0b1220;
    border-top: 1px solid #1e293b;
    padding: 14px 18px 18px 18px;
    flex: 1;
    display: flex;
    flex-direction: column;
  }
  .sim-sigml-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #94a3b8;
  }
  .sim-sigml-code {
    margin: 0;
    padding: 12px 14px;
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    color: #e2e8f0;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.8rem;
    line-height: 1.5;
    height: 190px;
    max-height: 190px;
    overflow-y: scroll;
    overflow-x: auto;
    tab-size: 2;
    white-space: pre;
    scrollbar-width: thin;
    scrollbar-color: #475569 #0f172a;
  }
  .sim-slot-foot {
    padding: 14px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.82rem;
    color: var(--muted);
    background: #ffffff;
    border-top: 1px solid var(--border);
  }
  .status-pill {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--green-bg);
    color: var(--green-tx);
  }
  .empty-box {
    text-align: center;
    padding: 64px 24px;
    background: #fff;
    border: 1px dashed var(--border-strong);
    border-radius: 14px;
    color: var(--muted);
  }
  .pager {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 14px;
    margin-top: 26px;
  }
  pre {
    background: #f8fafc;
    border: 1px solid var(--border);
    padding: 14px;
    border-radius: 10px;
    overflow: auto;
    max-height: 60vh;
    font-size: 0.82rem;
  }
</style>
</head>
<body>

<nav class="navbar">
  <div class="nav-inner">
    <div class="brand" onclick="switchView('explorer')">
      <div class="brand-logo">SA</div>
      <div class="brand-text">
        <strong>SignAtlas</strong>
        <small>FYP-DataSet-main · 5-Language HamNoSys Explorer &amp; Simulator</small>
      </div>
    </div>

    <div class="nav-actions">
      <button class="icon-btn active" id="navExplorer" onclick="switchView('explorer')">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
        Explorer
      </button>
      <button class="icon-btn" id="btnWords" onclick="openWordsModal()">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>
        All Words <span class="pill-count" id="wordsTotalBadge">...</span>
      </button>
      <button class="icon-btn simulate-btn" id="navSimulate" onclick="switchView('simulate')">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polygon points="5 3 19 12 5 21 5 3"/></svg>
        Simulate <span class="pill-count" id="simCountBadge">0</span>
      </button>
    </div>
  </div>
</nav>

<!-- ==================== EXPLORER VIEW ==================== -->
<div class="container" id="explorerView">
  <section class="filter-card">
    <div class="filter-row">
      <div class="field">
        <label>Search Sign Word / Number</label>
        <input type="text" id="q" placeholder="Type 1, one, accept, water, mother... (blank = all)" value="one" />
      </div>
      <div class="field">
        <label>Language (Multi-Select)</label>
        <div class="ms-wrap" id="langMs">
          <button type="button" class="ms-btn" onclick="toggleMs('langMs')">
            <span class="ms-btn-label" id="langMsLabel">All 5 Languages</span><span>▾</span>
          </button>
          <div class="ms-menu" id="langMsMenu">
            <div class="ms-menu-head">
              <span>Select one or more</span>
              <button type="button" class="ms-clear" onclick="clearMs('lang')">Clear</button>
            </div>
            <label class="ms-opt"><input type="checkbox" class="langCb" value="ISL" /> ISL — Indian</label>
            <label class="ms-opt"><input type="checkbox" class="langCb" value="BSL" /> BSL — British</label>
            <label class="ms-opt"><input type="checkbox" class="langCb" value="DGS" /> DGS — German</label>
            <label class="ms-opt"><input type="checkbox" class="langCb" value="GSL" /> GSL — Greek</label>
            <label class="ms-opt"><input type="checkbox" class="langCb" value="LSF" /> LSF — French</label>
          </div>
        </div>
      </div>
      <div class="field">
        <label>Module (Multi-Select)</label>
        <div class="ms-wrap" id="modMs">
          <button type="button" class="ms-btn" onclick="toggleMs('modMs')">
            <span class="ms-btn-label" id="modMsLabel">All Modules</span><span>▾</span>
          </button>
          <div class="ms-menu" id="modMsMenu">
            <div class="ms-menu-head">
              <span>Select one or more</span>
              <button type="button" class="ms-clear" onclick="clearMs('mod')">Clear</button>
            </div>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="handshape" /> 1. Handshape</label>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="orientation" /> 2. Orientation (Palm)</label>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="fingerdirection" /> 3. Finger Direction</label>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="location" /> 4. Location</label>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="movement_single" /> 5. Movement (Single-Handed)</label>
            <label class="ms-opt"><input type="checkbox" class="modCb" value="movement_two_hand" /> 6. Two-Hand Movement</label>
          </div>
        </div>
      </div>
      <div class="field">
        <label>Module Tag (Multi-Select)</label>
        <div class="ms-wrap" id="tagMs">
          <button type="button" class="ms-btn" id="tagMsBtn" onclick="toggleMs('tagMs')" disabled>
            <span class="ms-btn-label" id="tagMsLabel">Select module(s) first...</span><span>▾</span>
          </button>
          <div class="ms-menu" id="tagMsMenu"></div>
        </div>
      </div>
    </div>

    <div class="filter-subrow">
      <div class="seg-group" id="handedGroup">
        <button class="seg-btn active" data-val="all" onclick="setHanded('all', this)">All Hands</button>
        <button class="seg-btn" data-val="one" onclick="setHanded('one', this)">Single-Handed</button>
        <button class="seg-btn" data-val="two" onclick="setHanded('two', this)">Two-Handed (All)</button>
        <button class="seg-btn" data-val="two_sym" onclick="setHanded('two_sym', this)">Two-Handed · Sym</button>
        <button class="seg-btn" data-val="two_asym" onclick="setHanded('two_asym', this)">Two-Handed · Asym</button>
      </div>

      <div class="meta-controls">
        <select id="augTypeSelect" style="width:auto;padding:7px 10px;font-size:0.82rem;border-radius:8px;" title="Filter by Augmentation Type">
          <option value="all">All (Orig + Aug)</option>
          <option value="original">Originals Only</option>
          <option value="augmented_only">Augmented Only</option>
        </select>
        <label><input type="checkbox" id="includeAug" checked /> Include Augmented</label>
        <label><input type="checkbox" id="cleanOnly" /> Clean Only</label>
        <label><input type="checkbox" id="only5Lang" /> All-5-Lang Words</label>
        <button class="btn-sm" onclick="resetFilters()">Reset</button>
        <button class="btn-sm primary" onclick="exportCSV()">Export CSV</button>
      </div>
    </div>
  </section>

  <div class="status-strip">
    <div id="statusText">Loading dataset...</div>
    <div style="font-size:0.82rem;">Click <b>+ Select</b> on any sign videos, then click <b>Simulate</b> to play Real Video + SiGML Avatar concurrently.</div>
  </div>

  <div id="results"></div>
</div>

<!-- ==================== SIMULATE STUDIO VIEW ==================== -->
<div class="container hidden" id="simulateView">
  <section class="sim-header-card">
    <div class="sim-top">
      <h2 style="margin:0;">Concurrent Sign Video &amp; SiGML Simulator</h2>
      <div class="sim-toolbar">
        <button class="icon-btn simulate-btn" onclick="playBothSlots()">▶ Play Concurrently</button>
        <button class="btn-sm" onclick="stopBothSlots()">⏹ Stop</button>
        <button class="btn-sm" onclick="switchView('explorer')">← Back to Explorer</button>
      </div>
    </div>
    <div id="simQueue" class="sim-queue"></div>
  </section>

  <div class="sim-stage">
    <!-- SLOT A (Avatar 0: av0) -->
    <section class="sim-slot">
      <div class="sim-slot-head">
        <div class="slot-id-wrap">
          <span class="tag t-lang">SLOT A</span>
          <strong id="slotATitle">Empty</strong>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="btn-sm primary" onclick="playSlot(0)">▶ Play</button>
          <button class="btn-sm" onclick="copySlotSigml(0)">Copy SiGML</button>
          <button class="btn-sm" onclick="clearSlot(0)" title="Clear Slot A">✕</button>
        </div>
      </div>
      <div class="sim-media">
        <div class="media-box">
          <div class="media-label"><span>Sign Video</span><span id="slotALang">—</span></div>
          <video id="slotAVideo" controls muted playsinline></video>
        </div>
        <div class="media-box">
          <div class="media-label"><span>3D SiGML Avatar</span><span id="slotAAvStatus">av0 · Ready</span></div>
          <div class="avatar-wrap"><div class="CWASAAvatar av0"></div></div>
          <input class="statusExtra av0" type="text" readonly style="width:100%;border:none;border-top:1px solid #334155;background:#0f172a;color:#94a3b8;font-size:0.72rem;padding:4px 10px;outline:none;" value="" />
        </div>
      </div>
      <div class="sim-sigml-panel">
        <div class="sim-sigml-head"><span>SiGML XML</span><span id="slotASigmlFile">—</span></div>
        <pre class="sim-sigml-code" id="slotASigmlCode">No sign loaded in Slot A.</pre>
      </div>
    </section>

    <!-- SLOT B (Avatar 1: av1) -->
    <section class="sim-slot">
      <div class="sim-slot-head">
        <div class="slot-id-wrap">
          <span class="tag t-asym">SLOT B</span>
          <strong id="slotBTitle">Empty</strong>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <button class="btn-sm primary" onclick="playSlot(1)">▶ Play</button>
          <button class="btn-sm" onclick="copySlotSigml(1)">Copy SiGML</button>
          <button class="btn-sm" onclick="clearSlot(1)" title="Clear Slot B">✕</button>
        </div>
      </div>
      <div class="sim-media">
        <div class="media-box">
          <div class="media-label"><span>Sign Video</span><span id="slotBLang">—</span></div>
          <video id="slotBVideo" controls muted playsinline></video>
        </div>
        <div class="media-box">
          <div class="media-label"><span>3D SiGML Avatar</span><span id="slotBAvStatus">av1 · Ready</span></div>
          <div class="avatar-wrap"><div class="CWASAAvatar av1"></div></div>
          <input class="statusExtra av1" type="text" readonly style="width:100%;border:none;border-top:1px solid #334155;background:#0f172a;color:#94a3b8;font-size:0.72rem;padding:4px 10px;outline:none;" value="" />
        </div>
      </div>
      <div class="sim-sigml-panel">
        <div class="sim-sigml-head"><span>SiGML XML</span><span id="slotBSigmlFile">—</span></div>
        <pre class="sim-sigml-code" id="slotBSigmlCode">No sign loaded in Slot B.</pre>
      </div>
    </section>
  </div>
</div>

<!-- ==================== ALL WORDS COMPACT MODAL ==================== -->
<dialog id="wordsModal">
  <div class="modal-head">
    <strong>All Available Sign Words (<span id="wordsModalCount">0</span>)</strong>
    <div style="display:flex;gap:10px;align-items:center;flex:1;max-width:380px;">
      <input type="text" id="wordFilterInput" placeholder="Filter words..." style="padding:7px 12px;font-size:0.84rem;" oninput="renderWordsChips()" />
      <button class="btn-sm" onclick="document.getElementById('wordsModal').close()">Close</button>
    </div>
  </div>
  <div class="modal-body">
    <div class="words-chips" id="wordsChips"></div>
  </div>
</dialog>

<!-- ==================== SIGML VIEWER MODAL ==================== -->
<dialog id="sigmlModal">
  <div class="modal-head">
    <strong id="sigmlTitle">SiGML XML</strong>
    <button class="btn-sm" onclick="document.getElementById('sigmlModal').close()">Close</button>
  </div>
  <div class="modal-body">
    <pre id="sigmlBody"></pre>
  </div>
</dialog>

<script>
let page = 1;
const PAGE_SIZE = 12;
let handedVal = 'all';
let timer = null;
let moduleCatalog = {};
let allWordsList = [];
let selectedMap = new Map();
let renderedItems = [];
let queueItems = [];
let slotItems = [null, null];
let slotSigmlText = ['', ''];
let cwasaInitialized = false;
let pendingSlotBPlay = false;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

async function loadMeta() {
  const r = await fetch('/api/meta');
  const d = await r.json();
  moduleCatalog = d.module_tag_catalog || {};
  allWordsList = d.words || [];
  const augSel = document.getElementById('augTypeSelect');
  if (augSel && Array.isArray(d.augmentation_types)) {
    const cur = augSel.value;
    augSel.innerHTML = `<option value="all">All (Orig + Aug)</option>
      <option value="original">Originals Only</option>
      <option value="augmented_only">Augmented Only</option>` +
      d.augmentation_types.map(a => `<option value="${esc(a)}">Aug: ${esc(a)}</option>`).join('');
    if (cur) augSel.value = cur;
  }
  document.getElementById('wordsTotalBadge').textContent = String(allWordsList.length);
  document.getElementById('wordsModalCount').textContent = String(allWordsList.length);
}

function openWordsModal() {
  renderWordsChips();
  document.getElementById('wordsModal').showModal();
  document.getElementById('wordFilterInput').focus();
}

function renderWordsChips() {
  const q = document.getElementById('wordFilterInput').value.trim().toLowerCase();
  const list = q ? allWordsList.filter(w => w.word.includes(q)) : allWordsList;
  document.getElementById('wordsChips').innerHTML = list.map(w =>
    `<button class="wchip" onclick="pickWord('${esc(w.word)}')">${esc(w.word.replace(/_/g,' '))} <em>${w.langs}L</em></button>`
  ).join('');
}

function pickWord(word) {
  document.getElementById('q').value = word;
  document.getElementById('wordsModal').close();
  switchView('explorer');
  page = 1;
  runSearch();
}

function setHanded(val, btn) {
  handedVal = val;
  document.querySelectorAll('#handedGroup .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  page = 1;
  runSearch();
}

const MOD_LABELS = {
  handshape: 'Handshape',
  orientation: 'Orientation',
  fingerdirection: 'Finger Dir',
  location: 'Location',
  movement_single: 'Move (1-Hand)',
  movement_two_hand: 'Move (2-Hand)'
};
let selectedTagValues = new Set();

function toggleMs(wrapId) {
  const menu = document.getElementById(wrapId + 'Menu');
  const btn = document.querySelector(`#${wrapId} .ms-btn`);
  if (btn && btn.disabled) return;
  const willOpen = !menu.classList.contains('open');
  document.querySelectorAll('.ms-menu').forEach(m => m.classList.remove('open'));
  document.querySelectorAll('.ms-btn').forEach(b => b.classList.remove('open'));
  if (willOpen) {
    menu.classList.add('open');
    if (btn) btn.classList.add('open');
  }
}

document.addEventListener('click', (e) => {
  if (!e.target.closest('.ms-wrap')) {
    document.querySelectorAll('.ms-menu').forEach(m => m.classList.remove('open'));
    document.querySelectorAll('.ms-btn').forEach(b => b.classList.remove('open'));
  }
});

function getChecked(cls) {
  return Array.from(document.querySelectorAll('.' + cls + ':checked')).map(c => c.value);
}

function clearMs(kind) {
  if (kind === 'lang') {
    document.querySelectorAll('.langCb').forEach(c => c.checked = false);
    updateLangLabel();
  } else if (kind === 'mod') {
    document.querySelectorAll('.modCb').forEach(c => c.checked = false);
    selectedTagValues.clear();
    onModuleChange();
    return;
  } else if (kind === 'tag') {
    selectedTagValues.clear();
    document.querySelectorAll('.tagCb').forEach(c => c.checked = false);
    updateTagLabel();
  }
  page = 1;
  runSearch();
}

function updateLangLabel() {
  const vals = getChecked('langCb');
  const lbl = document.getElementById('langMsLabel');
  if (!vals.length) lbl.textContent = 'All 5 Languages';
  else if (vals.length <= 3) lbl.textContent = vals.join(', ');
  else lbl.textContent = `${vals.length} Languages Selected`;
}

function encodeRelPath(p) {
  return String(p || '').split('/').map(encodeURIComponent).join('/');
}

function updateTagLabel() {
  const vals = Array.from(selectedTagValues);
  const lbl = document.getElementById('tagMsLabel');
  const mods = getChecked('modCb');
  if (!mods.length) lbl.textContent = 'Select module(s) first...';
  else if (!vals.length) lbl.textContent = 'All Tags in Selected Module(s)';
  else if (vals.length === 1) lbl.textContent = vals[0].split(':').slice(1).join(':');
  else lbl.textContent = `${vals.length} Tags Selected`;
}

function onModuleChange() {
  const mods = getChecked('modCb');
  const modLbl = document.getElementById('modMsLabel');
  if (!mods.length) modLbl.textContent = 'All Modules';
  else if (mods.length <= 2) modLbl.textContent = mods.map(m => MOD_LABELS[m] || m).join(', ');
  else modLbl.textContent = `${mods.length} Modules Selected`;

  // Prune tags from unselected modules
  for (const tv of Array.from(selectedTagValues)) {
    const mk = tv.split(':', 1)[0];
    if (!mods.includes(mk)) selectedTagValues.delete(tv);
  }

  const tagBtn = document.getElementById('tagMsBtn');
  const tagMenu = document.getElementById('tagMsMenu');
  if (!mods.length) {
    tagBtn.disabled = true;
    tagMenu.classList.remove('open');
    tagMenu.innerHTML = '';
  } else {
    tagBtn.disabled = false;
    let html = `<div class="ms-menu-head"><span>Select one or more tags</span><button type="button" class="ms-clear" onclick="clearMs('tag')">Clear</button></div>`;
    for (const m of mods) {
      const entries = Object.entries(moduleCatalog[m] || {});
      html += `<div class="ms-group-lbl">${esc(MOD_LABELS[m] || m)} (${entries.length})</div>`;
      for (const [t, cnt] of entries) {
        const key = `${m}:${t}`;
        const chk = selectedTagValues.has(key) ? 'checked' : '';
        html += `<label class="ms-opt"><input type="checkbox" class="tagCb" value="${esc(key)}" ${chk} onchange="onTagToggle(this)" /> ${esc(t)} <span style="color:var(--muted);margin-left:auto;font-size:0.76rem;">${cnt}</span></label>`;
      }
    }
    tagMenu.innerHTML = html;
  }
  updateTagLabel();
  page = 1;
  runSearch();
}

function onTagToggle(cb) {
  if (cb.checked) selectedTagValues.add(cb.value);
  else selectedTagValues.delete(cb.value);
  updateTagLabel();
  page = 1;
  runSearch();
}

function resetFilters() {
  document.getElementById('q').value = '';
  document.querySelectorAll('.langCb, .modCb').forEach(c => c.checked = false);
  selectedTagValues.clear();
  updateLangLabel();
  onModuleChange();
  handedVal = 'all';
  document.querySelectorAll('#handedGroup .seg-btn').forEach((b, i) => b.classList.toggle('active', i === 0));
  document.getElementById('includeAug').checked = true;
  document.getElementById('augTypeSelect').value = 'all';
  document.getElementById('cleanOnly').checked = false;
  document.getElementById('only5Lang').checked = false;
  page = 1;
  runSearch();
}

function getParams(extra = {}) {
  const langs = getChecked('langCb');
  const mods = getChecked('modCb');
  const tags = Array.from(selectedTagValues);
  return new URLSearchParams({
    q: document.getElementById('q').value.trim(),
    langs: langs.join(','),
    handed: handedVal,
    module: mods.length ? mods.join(',') : 'all',
    module_tag: tags.length ? tags.join(',') : 'all',
    include_aug: document.getElementById('includeAug').checked ? '1' : '0',
    aug_type: document.getElementById('augTypeSelect').value || 'all',
    clean_only: document.getElementById('cleanOnly').checked ? '1' : '0',
    only_5lang: document.getElementById('only5Lang').checked ? '1' : '0',
    page: String(page),
    page_size: String(PAGE_SIZE),
    ...extra
  });
}

function exportCSV() {
  window.location.href = '/api/export?' + getParams({ format: 'csv' }).toString();
}

async function viewSigml(relPath) {
  const r = await fetch('/api/sigml?path=' + encodeURIComponent(relPath));
  document.getElementById('sigmlTitle').textContent = relPath;
  document.getElementById('sigmlBody').textContent = await r.text();
  document.getElementById('sigmlModal').showModal();
}

function toggleSelectByIdx(idx) {
  const item = renderedItems[idx];
  if (!item) return;
  const key = item.relative_path;
  if (selectedMap.has(key)) selectedMap.delete(key);
  else selectedMap.set(key, item);
  document.getElementById('simCountBadge').textContent = String(selectedMap.size);
  runSearch();
}

async function runSearch() {
  const r = await fetch('/api/search?' + getParams().toString());
  const data = await r.json();
  const activeMods = getChecked('modCb');

  document.getElementById('statusText').innerHTML =
    `Showing <b>${data.total_videos_matched}</b> sign video(s) across <b>${data.total_groups_matched}</b> word group(s)`;

  const root = document.getElementById('results');
  if (!data.groups.length) {
    root.innerHTML = `<div class="empty-box"><h3>No matching sign videos</h3><p>Try clearing a filter or pick any word from <b>All Words</b> in the top bar.</p></div>`;
    return;
  }

  renderedItems = [];
  let html = '';
  for (const grp of data.groups) {
    html += `<section class="group">
      <div class="group-head">
        <h2>${esc(grp.canonical_name.replace(/_/g, ' '))}</h2>
        <span>${grp.matched_video_count} video(s) · ${grp.matched_languages.join(', ')}</span>
      </div>
      <div class="grid">`;
    for (const [lg, items] of Object.entries(grp.videos_by_language)) {
      for (const it of items) {
        const itemIdx = renderedItems.push(it) - 1;
        const isSel = selectedMap.has(it.relative_path);
        const hClass = it.two_handed === 'one_handed' ? 't-one' : (it.two_handed === 'two_handed_asymmetric' ? 't-asym' : 't-sym');
        const hLabel = it.two_handed === 'one_handed' ? 'Single-Handed' :
                       (it.two_handed === 'two_handed_asymmetric' ? 'Two-Hand · Asym' : 'Two-Hand · Sym');
        const mods = it.modules || {};
        let modPreview = '';
        if (activeMods.length) {
          modPreview = activeMods.flatMap(m => (mods[m] || []).slice(0, 2)).slice(0, 5).join(', ') || '—';
        } else {
          const hs = (it.handshape || '').replace('ham', '');
          const palm = (it.palm_orientation || '').replace('hampalm', '');
          const ef = (it.ext_finger || '').replace('hamextfinger', '');
          modPreview = [hs, ef ? 'dir:' + ef : '', palm ? 'palm:' + palm : ''].filter(Boolean).join(' · ') || 'unlabeled';
        }
        html += `<article class="card ${isSel ? 'selected' : ''}">
          <video controls muted loop preload="metadata" src="/video/${encodeRelPath(it.relative_path)}"></video>
          <div class="card-body">
            <div class="tags">
              <span class="tag t-lang">${esc(lg)}</span>
              <span class="tag ${hClass}">${esc(hLabel)}</span>
              ${it.is_augmented ? `<span class="tag t-aug" title="${esc(it.augmentation_type || 'augmented')}">Aug: ${esc(it.augmentation_type || 'aug')}</span>` : ''}
              ${it.is_corrupt_0byte ? '<span class="tag t-warn">0-byte</span>' : ''}
            </div>
            <div class="card-title" title="Original: ${esc(it.relative_path)}">${esc(it.standardized_name || it.video_file)}</div>
            <div class="card-mod-tags" title="${esc(modPreview)}">${esc(modPreview)}</div>
            <div class="card-foot">
              <button class="select-btn ${isSel ? 'on' : ''}" onclick="toggleSelectByIdx(${itemIdx})">${isSel ? '✓ Selected' : '+ Select'}</button>
              ${it.sigml_rel_path ? `<button class="link-btn" onclick="viewSigmlByIdx(${itemIdx})">SiGML</button>` : '<span style="font-size:0.74rem;color:#94a3b8;">No SiGML</span>'}
            </div>
          </div>
        </article>`;
      }
    }
    html += `</div></section>`;
  }

  if (data.total_pages > 1) {
    html += `<div class="pager">
      <button class="btn-sm" ${page <= 1 ? 'disabled' : ''} onclick="page--; runSearch(); window.scrollTo(0,0);">◀ Prev</button>
      <span style="color:var(--muted);font-size:0.86rem;">Page ${page} of ${data.total_pages}</span>
      <button class="btn-sm" ${page >= data.total_pages ? 'disabled' : ''} onclick="page++; runSearch(); window.scrollTo(0,0);">Next ▶</button>
    </div>`;
  }
  root.innerHTML = html;
}

/* ==================== SIMULATE STUDIO (UEA VHG2026 CWASA + H.264) ==================== */
function initCWASAOnce() {
  if (cwasaInitialized) return;
  if (typeof CWASA !== 'undefined' && CWASA.init) {
    try {
      CWASA.init({
        avsbsl: ['anna', 'marc', 'francoise', 'luna', 'siggi'],
        avSettings: [
          { avList: 'avsbsl', initAv: 'anna', allowSiGMLText: true, initSpeed: 0 },
          { avList: 'avsbsl', initAv: 'marc', allowSiGMLText: true, initSpeed: 0 }
        ]
      });
      if (CWASA.addHook) {
        CWASA.addHook('avatarloaded', (e) => {
          const av = e && typeof e.av === 'number' ? e.av : 0;
          const p = av === 0 ? 'A' : 'B';
          document.getElementById(`slot${p}AvStatus`).textContent = `av${av} · Ready ✓`;
        });
        CWASA.addHook('sigmlloaded', (e) => {
          const av = e && typeof e.av === 'number' ? e.av : 0;
          const p = av === 0 ? 'A' : 'B';
          const frames = e && e.msg && e.msg.f ? ` (${e.msg.f} frames)` : '';
          document.getElementById(`slot${p}AvStatus`).textContent = `av${av} · Playing${frames} ✓`;
          if (av === 0 && pendingSlotBPlay) {
            pendingSlotBPlay = false;
            setTimeout(() => playSlot(1), 60);
          }
        });
      }
      cwasaInitialized = true;
    } catch (e) {
      console.warn('CWASA init warning:', e);
    }
  }
}

function clearSlot(slotIdx) {
  slotItems[slotIdx] = null;
  slotSigmlText[slotIdx] = '';
  const p = slotIdx === 0 ? 'A' : 'B';
  document.getElementById(`slot${p}Title`).textContent = 'Empty';
  document.getElementById(`slot${p}Lang`).textContent = '—';
  const vid = document.getElementById(`slot${p}Video`);
  vid.pause();
  vid.removeAttribute('src');
  vid.load();
  document.getElementById(`slot${p}SigmlFile`).textContent = '—';
  document.getElementById(`slot${p}SigmlCode`).textContent = `No sign loaded in Slot ${p}.`;
  if (typeof CWASA !== 'undefined' && CWASA.stopSiGML) {
    try { CWASA.stopSiGML(slotIdx); } catch (e) {}
  }
  renderSimQueue();
}

function switchView(view) {
  const isSim = (view === 'simulate');
  document.getElementById('explorerView').classList.toggle('hidden', isSim);
  document.getElementById('simulateView').classList.toggle('hidden', !isSim);
  document.getElementById('navExplorer').classList.toggle('active', !isSim);
  if (isSim) {
    initCWASAOnce();
    const selList = Array.from(selectedMap.values());
    // Clear any slot whose item was unselected from Explorer
    if (slotItems[0] && !selectedMap.has(slotItems[0].relative_path)) clearSlot(0);
    if (slotItems[1] && !selectedMap.has(slotItems[1].relative_path)) clearSlot(1);
    if (!slotItems[0] && selList.length >= 1) assignSlot(0, selList[0]);
    if (!slotItems[1] && selList.length >= 2) {
      const second = selList.find(x => !slotItems[0] || x.relative_path !== slotItems[0].relative_path);
      if (second) assignSlot(1, second);
    }
    if (selList.length < 2 && slotItems[1] && slotItems[0] && slotItems[1].relative_path === slotItems[0].relative_path) {
      clearSlot(1);
    }
    renderSimQueue();
  }
}

function viewSigmlByIdx(idx) {
  const it = renderedItems[idx];
  if (it && it.sigml_rel_path) viewSigml(it.sigml_rel_path);
}

function renderSimQueue() {
  queueItems = Array.from(selectedMap.values());
  const qEl = document.getElementById('simQueue');
  if (!queueItems.length) {
    qEl.innerHTML = `<div style="color:var(--muted);font-size:0.88rem;">No sign videos selected yet. Go back to <b>Explorer</b> and click <b>+ Select</b> on the sign videos you want to simulate.</div>`;
    return;
  }
  qEl.innerHTML = queueItems.map((it, qIdx) => {
    const isA = slotItems[0] && slotItems[0].relative_path === it.relative_path;
    const isB = slotItems[1] && slotItems[1].relative_path === it.relative_path;
    const cls = isA ? 'slot-a' : (isB ? 'slot-b' : '');
    return `<div class="q-item ${cls}">
      <span>${esc(it.standardized_name)}</span>
      <button class="slot-btn" onclick="assignSlotByIdx(0, ${qIdx})">Slot A</button>
      <button class="slot-btn" onclick="assignSlotByIdx(1, ${qIdx})">Slot B</button>
      <button class="slot-btn" onclick="removeSelectedByIdx(${qIdx})" title="Remove">✕</button>
    </div>`;
  }).join('');
}

function removeSelectedByIdx(qIdx) {
  const it = queueItems[qIdx];
  if (!it) return;
  const key = it.relative_path;
  selectedMap.delete(key);
  document.getElementById('simCountBadge').textContent = String(selectedMap.size);
  if (slotItems[0] && slotItems[0].relative_path === key) clearSlot(0);
  if (slotItems[1] && slotItems[1].relative_path === key) clearSlot(1);
  renderSimQueue();
}

function assignSlotByIdx(slotIdx, qIdx) {
  const it = queueItems[qIdx];
  if (it) assignSlot(slotIdx, it);
}

async function assignSlot(slotIdx, it) {
  const otherIdx = slotIdx === 0 ? 1 : 0;
  // Ensure the same video cannot occupy both Slot A and Slot B at the same time
  if (slotItems[otherIdx] && slotItems[otherIdx].relative_path === it.relative_path) {
    clearSlot(otherIdx);
  }
  slotItems[slotIdx] = it;
  const p = slotIdx === 0 ? 'A' : 'B';
  document.getElementById(`slot${p}Title`).textContent = it.standardized_name;
  document.getElementById(`slot${p}Lang`).textContent = it.language;
  const vid = document.getElementById(`slot${p}Video`);
  vid.src = '/video/' + encodeRelPath(it.relative_path);
  vid.load();

  slotSigmlText[slotIdx] = '';
  if (it.sigml_rel_path) {
    const r = await fetch('/api/sigml?path=' + encodeURIComponent(it.sigml_rel_path));
    slotSigmlText[slotIdx] = await r.text();
    document.getElementById(`slot${p}SigmlFile`).textContent = it.sigml_file || it.sigml_rel_path;
    document.getElementById(`slot${p}SigmlCode`).textContent = slotSigmlText[slotIdx];
  } else {
    document.getElementById(`slot${p}SigmlFile`).textContent = 'No .sigml file';
    document.getElementById(`slot${p}SigmlCode`).textContent = 'No SiGML XML file available for this video.';
  }
  renderSimQueue();
}

function cleanSigmlForCWASA(raw) {
  if (!raw) return '';
  // Strip <?xml ...?> header so Data.toDOM parses <sigml> cleanly
  return raw.replace(/^\s*<\?xml[^>]*\?>\s*/i, '').trim();
}

function playSlot(slotIdx) {
  const p = slotIdx === 0 ? 'A' : 'B';
  const vid = document.getElementById(`slot${p}Video`);
  if (slotItems[slotIdx]) {
    vid.currentTime = 0;
    vid.play().catch(() => {});
  }
  const sig = cleanSigmlForCWASA(slotSigmlText[slotIdx]);
  if (sig && typeof CWASA !== 'undefined' && CWASA.playSiGMLText) {
    document.getElementById(`slot${p}AvStatus`).textContent = `av${slotIdx} · Generating...`;
    try {
      const res = CWASA.playSiGMLText(sig, slotIdx);
      console.log(`CWASA.playSiGMLText(av=${slotIdx}):`, res);
    } catch (e) {
      document.getElementById(`slot${p}AvStatus`).textContent = `av${slotIdx} · ${e.message || 'Error'}`;
      console.error('CWASA play error:', e);
    }
  }
}

function playBothSlots() {
  if (slotItems[0] && slotItems[1]) {
    // Queue Slot B right after singleton AGI finishes generating Slot A (~150ms), with fallback timer
    pendingSlotBPlay = true;
    playSlot(0);
    setTimeout(() => {
      if (pendingSlotBPlay) {
        pendingSlotBPlay = false;
        playSlot(1);
      }
    }, 650);
  } else if (slotItems[0]) {
    playSlot(0);
  } else if (slotItems[1]) {
    playSlot(1);
  }
}

function stopBothSlots() {
  pendingSlotBPlay = false;
  ['slotAVideo', 'slotBVideo'].forEach(id => {
    const v = document.getElementById(id);
    v.pause();
    v.currentTime = 0;
  });
  if (typeof CWASA !== 'undefined' && CWASA.stopSiGML) {
    try { CWASA.stopSiGML(0); CWASA.stopSiGML(1); } catch (e) {}
  }
  document.getElementById('slotAAvStatus').textContent = 'av0 · Stopped';
  document.getElementById('slotBAvStatus').textContent = 'av1 · Stopped';
}

function copySlotSigml(slotIdx) {
  const txt = slotSigmlText[slotIdx];
  if (!txt) { alert('No SiGML XML available for this slot.'); return; }
  navigator.clipboard.writeText(txt).then(() => alert('SiGML XML copied to clipboard!'));
}

document.getElementById('q').addEventListener('input', () => {
  clearTimeout(timer);
  timer = setTimeout(() => { page = 1; runSearch(); }, 180);
});
document.querySelectorAll('.langCb').forEach(cb => {
  cb.addEventListener('change', () => { updateLangLabel(); page = 1; runSearch(); });
});
document.querySelectorAll('.modCb').forEach(cb => {
  cb.addEventListener('change', onModuleChange);
});
['includeAug', 'augTypeSelect', 'cleanOnly', 'only5Lang'].forEach(id => {
  document.getElementById(id).addEventListener('change', () => { page = 1; runSearch(); });
});

loadMeta().then(runSearch);
</script>
</body>
</html>
"""


class ExplorerHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _safe_dataset_file(self, rel_path):
        rel_norm = os.path.normpath(urllib.parse.unquote(rel_path).lstrip("/"))
        full_path = os.path.abspath(os.path.join(DATASET_DIR, rel_norm))
        root_abs = os.path.abspath(DATASET_DIR)
        if not full_path.startswith(root_abs + os.sep) or not os.path.isfile(full_path):
            return None
        return full_path

    def _serve_file_bytes(self, full_path, ctype, support_range=False):
        file_size = os.path.getsize(full_path)
        range_header = self.headers.get("Range") if support_range else None
        if range_header and range_header.startswith("bytes="):
            rng = range_header[6:].split(",")[0].strip()
            s_str, e_str = rng.split("-")
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else file_size - 1
            end = min(end, file_size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(full_path, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(65536, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if support_range:
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with open(full_path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

    def _query_filter(self, qs):
        langs_raw = qs.get("langs", [""])[0]
        langs = [x.strip() for x in langs_raw.split(",") if x.strip()] if langs_raw else None
        return filter_videos(
            query=qs.get("q", [""])[0],
            index_data=INDEX_CACHE,
            languages=langs,
            handed=qs.get("handed", ["all"])[0],
            module=qs.get("module", ["all"])[0],
            module_tag=qs.get("module_tag", ["all"])[0],
            clean_only=(qs.get("clean_only", ["0"])[0] == "1"),
            only_5lang=(qs.get("only_5lang", ["0"])[0] == "1"),
            include_augmented=(qs.get("include_aug", ["1"])[0] == "1"),
            aug_type=qs.get("aug_type", ["all"])[0],
        )

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/xslt":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                xslt = get_h2s_xslt()
                src_doc = LET.fromstring(raw)
                res_doc = xslt(src_doc)
                out_bytes = LET.tostring(res_doc, encoding="utf-8", xml_declaration=True)
                self.send_response(200)
                self.send_header("Content-Type", "application/xml; charset=utf-8")
                self.send_header("Content-Length", str(len(out_bytes)))
                self.end_headers()
                self.wfile.write(out_bytes)
            except Exception as e:
                err = str(e).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            return
        self.send_error(404)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # Same-origin proxy for UEA vhg2026 CWASA JS/CSS/WASM/Avatar files
        if path.startswith("/jas/"):
            sub = path[len("/jas/"):]
            local_f, ctype = fetch_uea_jas_asset(sub)
            if not local_f:
                self.send_error(404, f"CWASA asset not found: {sub}")
                return
            self._serve_file_bytes(local_f, ctype, support_range=False)
            return

        if path == "/animgencwa.wasm":
            local_f, ctype = fetch_uea_jas_asset("cwa/animgencwa.wasm")
            if not local_f:
                self.send_error(404, "WASM not found")
                return
            self._serve_file_bytes(local_f, ctype, support_range=False)
            return

        if path == "/api/meta":
            words = [
                {"word": canon, "langs": len(grp["languages_present"]), "videos": grp["total_videos"]}
                for canon, grp in INDEX_CACHE["groups"].items()
            ]
            payload = {
                "module_tag_catalog": INDEX_CACHE.get("module_tag_catalog", {}),
                "augmentation_types": INDEX_CACHE.get("augmentation_types", []),
                "words": words,
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/search":
            res = self._query_filter(qs)
            page = max(1, int(qs.get("page", ["1"])[0]))
            page_size = max(1, min(50, int(qs.get("page_size", ["12"])[0])))
            total_groups = len(res["groups"])
            total_pages = max(1, (total_groups + page_size - 1) // page_size)
            start = (page - 1) * page_size
            payload = {
                "query": res["query"],
                "match_type": res["match_type"],
                "total_groups_matched": total_groups,
                "total_videos_matched": res["total_videos_matched"],
                "page": page,
                "total_pages": total_pages,
                "groups": res["groups"][start:start + page_size],
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/export":
            res = self._query_filter(qs)
            fields = [
                "standardized_name", "canonical_name", "language", "video_file",
                "is_augmented", "augmentation_type",
                "relative_path", "hand_group", "two_handed",
                "handshape", "palm_orientation", "ext_finger",
                "motion_type", "contact_type", "body_zone", "sigml_file",
            ]
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for v in res["videos"]:
                w.writerow(v)
            body = buf.getvalue().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="filtered_sign_videos.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/sigml":
            rel = qs.get("path", [""])[0]
            full = self._safe_dataset_file(rel)
            if not full:
                self.send_error(404, "SiGML not found")
                return
            with open(full, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/video/"):
            rel = path[len("/video/"):]
            full = self._safe_dataset_file(rel)
            if not full:
                self.send_error(404, f"Video not found: {rel}")
                return
            playable_path = ensure_browser_playable_video(full)
            ctype = mimetypes.guess_type(playable_path)[0] or "video/mp4"
            self._serve_file_bytes(playable_path, ctype, support_range=True)
            return

        self.send_error(404)


def main():
    global INDEX_CACHE
    parser = argparse.ArgumentParser(description="Launch SignAtlas Explorer & Concurrent SiGML Simulator.")
    default_port = int(os.environ.get("PORT", "8765"))
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    parser.add_argument("--host", default=default_host, help="Bind host (default: 127.0.0.1 locally, 0.0.0.0 in cloud)")
    parser.add_argument("--port", type=int, default=default_port, help="Port (default: $PORT or 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild master index before starting")
    args = parser.parse_args()

    print("Loading master 6-module cross-language index...")
    INDEX_CACHE = load_index(force_rebuild=args.rebuild)
    url = f"http://{args.host}:{args.port}"
    print(f"SignAtlas running at: {url}  (FFmpeg H.264 auto-transcode: {'ON' if FFMPEG_EXE else 'OFF'})")
    if not args.no_browser and args.host == "127.0.0.1":
        webbrowser.open(url)
    server = ThreadingHTTPServer((args.host, args.port), ExplorerHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SignAtlas.")


if __name__ == "__main__":
    main()
