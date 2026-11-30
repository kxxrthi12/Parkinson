"""Dependency-light browser UI for running the trained research prototype.

The full project includes a Streamlit app, but this server intentionally uses
only the Python standard library so the trained model can be exercised even in
restricted local environments.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.constants import CONFIDENCE_NOTICE, DISCLAIMER
from src.utils.config import load_config, resolve_path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "config.yaml")
SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _safe_print(message: str) -> None:
    if getattr(sys, "stdout", None) is not None:
        print(message)


def _runtime_pythonpath() -> str | None:
    """Return an optional bundled dependency path for subprocess inference."""
    configured = os.environ.get("PARKINSONS_PYTHONPATH")
    if configured:
        return configured
    bundled_runtime = ROOT / "work" / "py312-runtime"
    if bundled_runtime.exists() and sys.version_info[:2] == (3, 12):
        return str(bundled_runtime)
    return None


def _predict(payload: bytes, filename: str) -> dict:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED:
        raise ValueError("Unsupported image file type.")
    limit = int(float(CONFIG["security"].get("upload_size_limit_mb", 10)) * 1024 * 1024)
    if not payload:
        raise ValueError("No image bytes were uploaded.")
    if len(payload) > limit:
        raise ValueError("Uploaded image exceeds the configured size limit.")

    python_executable = os.environ.get("PARKINSONS_PYTHON", sys.executable)
    runtime_path = _runtime_pythonpath()

    upload_dir = resolve_path(CONFIG["security"].get("upload_dir", "data/processed/uploads"))
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"{uuid.uuid4().hex}{extension}"
    temp_path.write_bytes(payload)

    env = os.environ.copy()
    paths = [str(ROOT)]
    if runtime_path:
        paths.insert(0, runtime_path)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    try:
        command = [
            python_executable,
            "-m",
            "src.inference.cli",
            "--config",
            "configs/config.yaml",
            "--image",
            str(temp_path),
            "--include-gradcam",
        ]
        if not CONFIG["inference"].get("ensemble_model_paths"):
            command.extend(["--model", CONFIG["inference"].get("model_path", "models/final_model.pt")])

        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
        return json.loads(completed.stdout)
    finally:
        temp_path.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    """HTTP request handler."""

    server_version = "ParkinsonsMRIResearchPrototype/0.1"

    def _send(self, status: int, body: str | bytes, content_type: str) -> None:
        payload = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            model_label = "ensemble" if CONFIG["inference"].get("ensemble_model_paths") else CONFIG["inference"].get("model_path")
            self._send(200, json.dumps({"status": "ok", "model": model_label}), "application/json")
            return
        self._send(200, self._page(), "text/html; charset=utf-8")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/predict":
            self._send(404, json.dumps({"error": "Not found"}), "application/json")
            return
        filename = parse_qs(parsed.query).get("filename", ["upload.png"])[0]
        length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(length)
        try:
            result = _predict(payload, filename)
            self._send(200, json.dumps(result), "application/json")
        except Exception as exc:  # noqa: BLE001
            self._send(400, json.dumps({"error": str(exc)}), "application/json")

    def log_message(self, format: str, *args: object) -> None:
        _safe_print(f"{self.address_string()} - {format % args}")

    def _page(self) -> str:
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Parkinson's MRI Research Prototype</title>
  <script>
    (() => {{
      let savedTheme = null;
      try {{
        savedTheme = window.localStorage ? window.localStorage.getItem('mri-theme') : null;
      }} catch {{
        savedTheme = null;
      }}
      const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      document.documentElement.dataset.theme = savedTheme || (prefersDark ? 'dark' : 'light');
    }})();
  </script>
  <style>
    * {{ box-sizing: border-box; }}
    :root {{
      color-scheme: light;
      --bg: #eef2f6;
      --surface: #ffffff;
      --surface-muted: #f8fafc;
      --surface-raised: #fbfcfe;
      --text: #17202a;
      --text-muted: #5c6d7d;
      --border: #d7dfeb;
      --border-strong: #9eb2c6;
      --header: #1f3349;
      --header-text: #ffffff;
      --header-muted: #d9e6f2;
      --accent: #1264a3;
      --accent-soft: #2f9e8f;
      --warning-bg: #fff8e8;
      --warning-border: #f4c768;
      --preview-bg: #0f1720;
      --preview-text: #cdd6e1;
      --bar-bg: #e3e9f0;
      --normal-bg: #e8f7ef;
      --normal-text: #12633c;
      --parkinson-bg: #fdeaea;
      --parkinson-text: #9b2226;
      --uncertain-bg: #fff4d6;
      --uncertain-text: #8a5a00;
      --shadow: 0 10px 24px rgba(22, 34, 51, 0.06);
    }}
    :root[data-theme="dark"] {{
      color-scheme: dark;
      --bg: #0f1419;
      --surface: #171d25;
      --surface-muted: #202a34;
      --surface-raised: #1b232d;
      --text: #edf3f8;
      --text-muted: #b5c2ce;
      --border: #314051;
      --border-strong: #61758a;
      --header: #111820;
      --header-text: #f7fbff;
      --header-muted: #b7c8d9;
      --accent: #5aa9e6;
      --accent-soft: #45c7b2;
      --warning-bg: #2b2415;
      --warning-border: #b68a2d;
      --preview-bg: #070b10;
      --preview-text: #d8e3ee;
      --bar-bg: #2f3a45;
      --normal-bg: #163529;
      --normal-text: #8ce0b1;
      --parkinson-bg: #3e2024;
      --parkinson-text: #ff9b9b;
      --uncertain-bg: #3b3015;
      --uncertain-text: #ffd36a;
      --shadow: 0 14px 30px rgba(0, 0, 0, 0.28);
    }}
    body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; color: var(--text); background: var(--bg); transition: background 180ms ease, color 180ms ease; }}
    header {{ background: var(--header); color: var(--header-text); padding: 28px 32px; border-bottom: 5px solid var(--accent-soft); }}
    .header-row {{ display: flex; align-items: center; justify-content: space-between; gap: 18px; max-width: 1120px; margin: 0 auto; }}
    header h1 {{ margin: 0 0 6px; font-size: clamp(1.6rem, 2.4vw, 2.4rem); }}
    header p {{ margin: 0; color: var(--header-muted); }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
    section {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 20px; margin-bottom: 18px; box-shadow: var(--shadow); }}
    button {{ background: var(--accent); color: white; border: 0; border-radius: 6px; padding: 11px 16px; cursor: pointer; font-weight: 700; }}
    button:disabled {{ background: var(--border-strong); cursor: not-allowed; }}
    .button-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }}
    .secondary-button {{ background: transparent; color: var(--accent); border: 1px solid var(--border-strong); }}
    .secondary-button:disabled {{ color: var(--text-muted); background: var(--surface-muted); border-color: var(--border); }}
    button:focus-visible, input:focus-visible {{ outline: 3px solid var(--accent-soft); outline-offset: 3px; }}
    input {{ padding: 8px 0; width: 100%; }}
    .theme-toggle {{ display: inline-flex; align-items: center; gap: 10px; color: var(--header-text); font-weight: 700; white-space: nowrap; }}
    .theme-toggle input {{ position: absolute; opacity: 0; width: 1px; height: 1px; }}
    .switch {{ position: relative; width: 54px; height: 30px; flex: 0 0 auto; border-radius: 999px; background: rgba(255, 255, 255, 0.24); border: 1px solid rgba(255, 255, 255, 0.35); transition: background 180ms ease, border-color 180ms ease; }}
    .switch::after {{ content: ""; position: absolute; top: 4px; left: 4px; width: 20px; height: 20px; border-radius: 50%; background: #ffffff; box-shadow: 0 2px 7px rgba(0, 0, 0, 0.25); transition: transform 180ms ease, background 180ms ease; }}
    .theme-toggle input:checked + .switch {{ background: var(--accent-soft); border-color: var(--accent-soft); }}
    .theme-toggle input:checked + .switch::after {{ transform: translateX(24px); background: #071015; }}
    .warning {{ background: var(--warning-bg); border-color: var(--warning-border); }}
    .layout {{ display: grid; grid-template-columns: minmax(260px, 0.95fr) minmax(300px, 1.05fr); gap: 18px; align-items: start; }}
    .upload-box {{ border: 2px dashed var(--border-strong); border-radius: 8px; padding: 16px; background: var(--surface-muted); }}
    .preview {{ width: 100%; min-height: 280px; display: grid; place-items: center; border: 1px solid var(--border); background: var(--preview-bg); border-radius: 8px; overflow: hidden; color: var(--preview-text); margin-top: 14px; }}
    .preview img {{ width: 100%; height: 100%; max-height: 460px; object-fit: contain; display: none; }}
    .placeholder {{ padding: 24px; text-align: center; }}
    .result-panel {{ border: 1px solid var(--border); border-radius: 8px; padding: 18px; background: var(--surface-raised); min-height: 280px; }}
    .result-panel.empty {{ display: grid; place-items: center; color: var(--text-muted); text-align: center; }}
    .badge {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 7px 11px; font-size: 0.86rem; font-weight: 800; letter-spacing: 0; }}
    .badge.normal {{ background: var(--normal-bg); color: var(--normal-text); }}
    .badge.parkinson {{ background: var(--parkinson-bg); color: var(--parkinson-text); }}
    .badge.uncertain {{ background: var(--uncertain-bg); color: var(--uncertain-text); }}
    .verdict {{ margin: 14px 0 4px; font-size: clamp(1.45rem, 2.5vw, 2.2rem); line-height: 1.1; }}
    .subtle {{ color: var(--text-muted); }}
    .prob-row {{ margin: 18px 0; }}
    .prob-label {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 7px; }}
    .bar {{ height: 12px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; }}
    .bar span {{ display: block; height: 100%; width: 0%; background: var(--accent-soft); transition: width 280ms ease; }}
    .bar.parkinson span {{ background: #d94848; }}
    .confidence-card {{ display: grid; grid-template-columns: 1fr auto; gap: 8px 14px; align-items: center; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); padding: 14px; margin: 18px 0; }}
    .confidence-title {{ font-size: 0.86rem; color: var(--text-muted); font-weight: 700; text-transform: uppercase; }}
    .confidence-value {{ font-size: 1.35rem; font-weight: 850; }}
    .confidence-meter {{ grid-column: 1 / -1; height: 10px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; }}
    .confidence-meter span {{ display: block; height: 100%; background: var(--accent); transition: width 280ms ease; }}
    .pipeline {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin: 18px 0; }}
    .pipeline-step {{ border: 1px solid var(--border); background: var(--surface); border-radius: 8px; padding: 10px; min-height: 58px; }}
    .pipeline-step strong {{ display: block; font-size: 0.82rem; color: var(--text-muted); text-transform: uppercase; margin-bottom: 4px; }}
    .pipeline-step span {{ font-weight: 800; }}
    .feature-grid {{ display: grid; grid-template-columns: minmax(0, 1.08fr) minmax(220px, 0.92fr); gap: 14px; margin: 18px 0; }}
    .feature-panel {{ border: 1px solid var(--border); border-radius: 8px; background: var(--surface); padding: 14px; }}
    .feature-panel h4 {{ margin: 0 0 10px; font-size: 1rem; }}
    .quality-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin: 12px 0; }}
    .quality-stat {{ border: 1px solid var(--border); border-radius: 8px; padding: 9px; background: var(--surface-muted); }}
    .quality-stat strong {{ display: block; color: var(--text-muted); font-size: 0.78rem; text-transform: uppercase; }}
    .quality-stat span {{ display: block; font-weight: 850; margin-top: 4px; }}
    .quality-list {{ margin: 8px 0 0; padding-left: 18px; color: var(--text-muted); }}
    .cnn-preview img {{ display: block; width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: var(--preview-bg); border: 1px solid var(--border); border-radius: 8px; }}
    .gradcam-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 18px; }}
    .gradcam-figure {{ margin: 0; }}
    .gradcam-figure img {{ display: block; width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: var(--preview-bg); border: 1px solid var(--border); border-radius: 8px; }}
    .gradcam-figure figcaption {{ color: var(--text-muted); font-weight: 750; font-size: 0.9rem; margin-top: 7px; }}
    .status {{ min-height: 24px; color: var(--text-muted); font-weight: 650; }}
    .small {{ font-size: 0.92rem; line-height: 1.45; }}
    @media (max-width: 820px) {{ .layout, .gradcam-grid, .pipeline, .feature-grid {{ grid-template-columns: 1fr; }} main {{ padding: 16px; }} header {{ padding: 22px 18px; }} .header-row {{ align-items: flex-start; flex-direction: column; }} }}
  </style>
</head>
<body>
  <header>
    <div class="header-row">
      <div>
        <h1>Parkinson's MRI Research Prototype</h1>
        <p>Research prototype results. Not a clinical diagnostic system.</p>
      </div>
      <label class="theme-toggle" for="themeToggle">
        <span>Dark mode</span>
        <input id="themeToggle" type="checkbox" role="switch" aria-label="Dark mode">
        <span class="switch" aria-hidden="true"></span>
      </label>
    </div>
  </header>
  <main>
    <section class="warning">
      <strong>Medical safety notice</strong>
      <p>{html.escape(DISCLAIMER)}</p>
      <p>{html.escape(CONFIDENCE_NOTICE)}</p>
    </section>
    <section>
      <h2>MRI Prediction</h2>
      <div class="layout">
        <div class="upload-box">
          <label for="file"><strong>Upload MRI image</strong></label>
          <input id="file" type="file" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff">
          <div class="button-row">
            <button id="predictButton" onclick="predict()">Run Prediction</button>
            <button id="reportButton" class="secondary-button" onclick="downloadReport()" disabled>Download Report</button>
          </div>
          <p id="status" class="status"></p>
          <div class="preview">
            <img id="previewImage" alt="Uploaded MRI preview">
            <div id="previewPlaceholder" class="placeholder">Uploaded MRI preview will appear here.</div>
          </div>
        </div>
        <div id="resultPanel" class="result-panel empty">
          <div>
            <strong>No prediction yet</strong>
            <p class="subtle">Choose an image and run the model to see the research classifier result.</p>
          </div>
        </div>
      </div>
    </section>
  </main>
  <script>
    const fileInput = document.getElementById('file');
    const previewImage = document.getElementById('previewImage');
    const previewPlaceholder = document.getElementById('previewPlaceholder');
    const resultPanel = document.getElementById('resultPanel');
    const button = document.getElementById('predictButton');
    const reportButton = document.getElementById('reportButton');
    const themeToggle = document.getElementById('themeToggle');
    let lastPrediction = null;
    let lastFileName = '';

    function saveThemePreference(theme) {{
      try {{
        if (window.localStorage) {{
          window.localStorage.setItem('mri-theme', theme);
        }}
      }} catch {{
      }}
    }}

    function applyTheme(theme) {{
      document.documentElement.dataset.theme = theme;
      saveThemePreference(theme);
      themeToggle.checked = theme === 'dark';
    }}

    applyTheme(document.documentElement.dataset.theme || 'light');
    themeToggle.addEventListener('change', () => {{
      applyTheme(themeToggle.checked ? 'dark' : 'light');
    }});

    fileInput.addEventListener('change', () => {{
      const file = fileInput.files[0];
      lastPrediction = null;
      reportButton.disabled = true;
      resultPanel.className = 'result-panel empty';
      resultPanel.innerHTML = '<div><strong>No prediction yet</strong><p class="subtle">Run the model to classify this uploaded MRI image.</p></div>';
      if (!file) {{
        lastFileName = '';
        previewImage.style.display = 'none';
        previewImage.removeAttribute('src');
        previewPlaceholder.style.display = 'block';
        return;
      }}
      lastFileName = file.name;
      previewImage.src = URL.createObjectURL(file);
      previewImage.style.display = 'block';
      previewPlaceholder.style.display = 'none';
    }});

    function percent(value) {{
      return (Number(value || 0) * 100).toFixed(2) + '%';
    }}

    function escapeHtml(value) {{
      const entities = {{ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }};
      return String(value ?? '').replace(/[&<>"']/g, character => entities[character]);
    }}

    function safeImageSrc(value) {{
      const src = String(value || '');
      return src.startsWith('data:image/') ? src : '';
    }}

    function gradcamSection(json) {{
      const gradcam = json.gradcam || {{}};
      const heatmap = safeImageSrc(gradcam.heatmap_image);
      const overlay = safeImageSrc(gradcam.overlay_image);
      if (!heatmap || !overlay) {{
        return '<p class="small">Grad-CAM images were not returned for this prediction.</p>';
      }}
      return `
        <div class="gradcam-grid">
          <figure class="gradcam-figure">
            <img src="${{heatmap}}" alt="Grad-CAM heatmap">
            <figcaption>Grad-CAM heatmap</figcaption>
          </figure>
          <figure class="gradcam-figure">
            <img src="${{overlay}}" alt="Grad-CAM overlay on original MRI">
            <figcaption>Grad-CAM overlay on original MRI</figcaption>
          </figure>
        </div>
        <p class="small">${{escapeHtml(gradcam.notice || json.gradcam_notice || '')}}</p>
      `;
    }}

    function transformerAttentionSection(json) {{
      const attention = json.transformer_attention || {{}};
      const heatmap = safeImageSrc(attention.heatmap_image);
      const overlay = safeImageSrc(attention.overlay_image);
      if (!attention.available || !heatmap || !overlay) {{
        return '';
      }}
      return `
        <div class="gradcam-grid">
          <figure class="gradcam-figure">
            <img src="${{heatmap}}" alt="Transformer attention heatmap">
            <figcaption>Transformer attention heatmap</figcaption>
          </figure>
          <figure class="gradcam-figure">
            <img src="${{overlay}}" alt="Transformer attention overlay on original MRI">
            <figcaption>Transformer attention overlay</figcaption>
          </figure>
        </div>
        <p class="small">${{escapeHtml(attention.notice || '')}}</p>
      `;
    }}

    function qualityMetric(label, value, suffix = '') {{
      const numeric = Number(value);
      const display = Number.isFinite(numeric) ? numeric.toFixed(label === 'Blur score' ? 4 : 1) + suffix : 'N/A';
      return `<div class="quality-stat"><strong>${{escapeHtml(label)}}</strong><span>${{display}}</span></div>`;
    }}

    function qualitySection(json) {{
      const comparison = json.quality_comparison || {{}};
      const quality = comparison.before || json.quality_assessment || {{}};
      const after = comparison.after || {{}};
      if (!quality.status) return '';
      const status = String(quality.status || 'Review recommended');
      const badgeClass = status === 'Good' ? 'normal' : (status === 'Poor quality' ? 'parkinson' : 'uncertain');
      const warnings = Array.isArray(quality.warnings) && quality.warnings.length
        ? quality.warnings
        : ['No major quality warnings detected.'];
      const suggestions = Array.isArray(quality.suggestions) && quality.suggestions.length
        ? quality.suggestions
        : ['Use clinically appropriate MRI acquisition and expert review for real decisions.'];
      return `
        <div class="feature-panel">
          <h4>Image quality check</h4>
          <span class="badge ${{badgeClass}}">${{escapeHtml(status)}}</span>
          <div class="quality-grid">
            ${{qualityMetric('Before score', quality.score, '/100')}}
            ${{qualityMetric('After score', after.score, '/100')}}
            ${{qualityMetric('Contrast', Number(quality.contrast || 0) * 100, '%')}}
            ${{qualityMetric('Brightness', Number(quality.brightness || 0) * 100, '%')}}
            ${{qualityMetric('Blur score', quality.blur_score)}}
            ${{qualityMetric('Score change', comparison.score_delta)}}
          </div>
          <p class="small"><strong>Warnings:</strong></p>
          <ul class="quality-list">${{warnings.map(item => `<li>${{escapeHtml(item)}}</li>`).join('')}}</ul>
          <p class="small"><strong>Suggested preprocessing:</strong></p>
          <ul class="quality-list">${{suggestions.map(item => `<li>${{escapeHtml(item)}}</li>`).join('')}}</ul>
        </div>
      `;
    }}

    function aiExplanationSection(json) {{
      const explanation = json.ai_explanation || {{}};
      if (!explanation.summary) return '';
      return `
        <div class="feature-panel">
          <h4>AI result explanation</h4>
          <p class="small">${{escapeHtml(explanation.summary)}}</p>
          <p class="small">${{escapeHtml(explanation.notice || '')}}</p>
        </div>
      `;
    }}

    function preprocessingPreviewSection(json) {{
      const src = safeImageSrc(json.preprocessing_preview_image);
      if (!src) return '';
      return `
        <div class="feature-panel cnn-preview">
          <h4>CNN input preview</h4>
          <img src="${{src}}" alt="CNN input after preprocessing">
          <p class="small">This is the image after model preprocessing and before CNN classification.</p>
        </div>
      `;
    }}

    function renderResult(json) {{
      const parkinson = Number(json.parkinson_probability || 0);
      const normal = Number(json.normal_probability || 0);
      const confidence = Number(json.confidence || 0);
      const predictedParkinson = json.prediction === 'Parkinson';
      const badgeClass = json.uncertain ? 'uncertain' : (predictedParkinson ? 'parkinson' : 'normal');
      const badgeText = json.uncertain ? 'Uncertain prediction' : (predictedParkinson ? 'Parkinson pattern detected' : 'No Parkinson pattern detected');
      const displayPrediction = predictedParkinson ? "Parkinson's" : 'Normal';
      const verdict = json.uncertain ? 'Prediction: Uncertain' : `Prediction: ${{displayPrediction}}`;
      const confidenceLevel = json.confidence_level || confidenceBand(confidence, normal, parkinson, json.uncertain);
      const processing = json.processing || {{}};
      const imageSize = Array.isArray(processing.image_size) ? processing.image_size.join(' x ') : '128 x 128';
      const preprocessingSteps = Array.isArray(processing.preprocessing_steps) ? processing.preprocessing_steps : [];
      const preprocessingText = preprocessingSteps.length
        ? `<p class="small"><strong>Preprocessing used:</strong> ${{preprocessingSteps.map(escapeHtml).join(', ')}}</p>`
        : '';
      const explanation = json.uncertain
        ? 'The model probabilities are close. Additional expert review is recommended.'
        : (predictedParkinson
          ? 'The research model classified this image as Parkinson.'
          : 'The research model classified this image as Normal.');

      resultPanel.className = 'result-panel';
      resultPanel.innerHTML = `
        <span class="badge ${{badgeClass}}">${{badgeText}}</span>
        <h3 class="verdict">${{verdict}}</h3>
        <p class="subtle">${{explanation}}</p>
        <div class="pipeline">
          <div class="pipeline-step"><strong>Input</strong><span>Uploaded MRI</span></div>
          <div class="pipeline-step"><strong>Processing</strong><span>${{processing.grayscale ? 'Grayscale' : 'RGB'}} / ${{imageSize}}</span></div>
          <div class="pipeline-step"><strong>Analysis</strong><span>${{escapeHtml(processing.analyzer || 'CNN')}}</span></div>
        </div>
        ${{preprocessingText}}
        <div class="feature-grid">
          ${{qualitySection(json)}}
          ${{preprocessingPreviewSection(json)}}
        </div>
        <div class="prob-row">
          <div class="prob-label"><span>Normal probability</span><span>${{percent(normal)}}</span></div>
          <div class="bar"><span style="width: ${{normal * 100}}%"></span></div>
        </div>
        <div class="prob-row">
          <div class="prob-label"><span>Parkinson probability</span><span>${{percent(parkinson)}}</span></div>
          <div class="bar parkinson"><span style="width: ${{parkinson * 100}}%"></span></div>
        </div>
        <div class="confidence-card">
          <div>
            <div class="confidence-title">Confidence level</div>
            <div class="confidence-value">${{confidenceLevel}}</div>
          </div>
          <div><strong>${{percent(confidence)}}</strong></div>
          <div class="confidence-meter"><span style="width: ${{confidence * 100}}%"></span></div>
        </div>
        ${{gradcamSection(json)}}
        ${{transformerAttentionSection(json)}}
        ${{aiExplanationSection(json)}}
        <p class="small">${{escapeHtml(json.confidence_notice)}}</p>
        <p class="small"><strong>Disclaimer:</strong> ${{escapeHtml(json.disclaimer)}}</p>
      `;
      reportButton.disabled = false;
    }}

    function confidenceBand(confidence, normal, parkinson, uncertain) {{
      if (uncertain) return 'Low';
      const margin = Math.abs(normal - parkinson);
      if (confidence >= 0.85 && margin >= 0.50) return 'High';
      if (confidence >= 0.70 && margin >= 0.25) return 'Moderate';
      return 'Low';
    }}

    function downloadReport() {{
      if (!lastPrediction) return;
      const json = lastPrediction;
      const quality = json.quality_assessment || {{}};
      const qualityComparison = json.quality_comparison || {{}};
      const processing = json.processing || {{}};
      const steps = Array.isArray(processing.preprocessing_steps) ? processing.preprocessing_steps.join(', ') : 'Not available';
      const warnings = Array.isArray(quality.warnings) && quality.warnings.length ? quality.warnings.join('; ') : 'No major quality warnings detected.';
      const suggestions = Array.isArray(quality.suggestions) && quality.suggestions.length ? quality.suggestions.join('; ') : 'Use expert review for real clinical decisions.';
      const lines = [
        "Parkinson's MRI Research Prototype - Prediction Report",
        `File: ${{lastFileName || 'Uploaded MRI'}}`,
        `Prediction: ${{json.prediction || 'Not available'}}`,
        `Normal probability: ${{percent(json.normal_probability)}}`,
        `Parkinson probability: ${{percent(json.parkinson_probability)}}`,
        `Confidence: ${{percent(json.confidence)}} (${{json.confidence_level || 'Not available'}})`,
        `Uncertain: ${{json.uncertain ? 'Yes' : 'No'}}`,
        `Image quality: ${{quality.status || 'Not available'}} (${{quality.score ?? 'N/A'}}/100)`,
        `After preprocessing quality: ${{qualityComparison.after?.status || 'Not available'}} (${{qualityComparison.after?.score ?? 'N/A'}}/100)`,
        `Quality score change: ${{qualityComparison.score_delta ?? 'N/A'}}`,
        `Quality warnings: ${{warnings}}`,
        `Suggested preprocessing: ${{suggestions}}`,
        `Preprocessing used: ${{steps}}`,
        `Model: ${{json.model_name || 'Not available'}}`,
        "",
        json.ai_explanation?.report || "",
        "",
        json.confidence_notice || "",
        json.disclaimer || ""
      ];
      const blob = new Blob([lines.join('\\n')], {{ type: 'text/plain;charset=utf-8' }});
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'mri_prediction_report.txt';
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    }}

    async function predict() {{
      const status = document.getElementById('status');
      const file = fileInput.files[0];
      if (!file) {{ status.textContent = 'Choose an MRI image first.'; return; }}
      button.disabled = true;
      status.textContent = 'Running prediction...';
      try {{
        const response = await fetch('/predict?filename=' + encodeURIComponent(file.name), {{
          method: 'POST',
          body: file
        }});
        const json = await response.json();
        if (!response.ok) {{
          throw new Error(json.error || 'Prediction failed.');
        }}
        lastPrediction = json;
        lastFileName = file.name;
        status.textContent = 'Prediction complete.';
        renderResult(json);
      }} catch (error) {{
        lastPrediction = null;
        reportButton.disabled = true;
        status.textContent = 'Prediction failed.';
        resultPanel.className = 'result-panel';
        resultPanel.innerHTML = `<span class="badge uncertain">Error</span><h3 class="verdict">Could not process image</h3><p class="subtle">${{error.message}}</p>`;
      }} finally {{
        button.disabled = false;
      }}
    }}
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dependency-light research web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    _safe_print(f"Running at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
