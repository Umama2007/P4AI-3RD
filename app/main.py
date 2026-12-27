"""Step 8: FastAPI web application with minimal HTML upload UI and REST `/predict` endpoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
import html
import logging
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from app.inference import PROTOTYPE_DISCLAIMER, RoadDamagePredictor
from src.config import load_config

logger = logging.getLogger(__name__)
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def _render_html_page(max_mb: int, disclaimer: str) -> str:
    safe_disclaimer = html.escape(disclaimer, quote=True)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Road Damage Classifier — Research Prototype</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --warn-bg: #451a03;
      --warn-border: #f59e0b;
      --warn-text: #fde68a;
      --ok: #10b981;
      --bad: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 2rem 1rem;
    }}
    .container {{
      width: 100%;
      max-width: 640px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.75rem;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }}
    h1 {{
      margin: 0 0 0.4rem 0;
      font-size: 1.55rem;
    }}
    .subtitle {{
      margin: 0 0 1.25rem 0;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .disclaimer {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      padding: 0.85rem 1rem;
      border-radius: 10px;
      font-size: 0.92rem;
      font-weight: 600;
      margin-bottom: 1.4rem;
    }}
    .upload-box {{
      border: 2px dashed var(--border);
      border-radius: 12px;
      padding: 1.5rem;
      text-align: center;
      transition: border-color 0.2s;
    }}
    .upload-box:hover {{ border-color: var(--accent); }}
    input[type="file"] {{
      color: var(--muted);
      margin-bottom: 1rem;
      max-width: 100%;
    }}
    button {{
      background: var(--accent);
      color: #020617;
      font-weight: 700;
      border: none;
      border-radius: 8px;
      padding: 0.7rem 1.4rem;
      font-size: 0.96rem;
      cursor: pointer;
    }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
    #preview {{
      max-width: 100%;
      max-height: 260px;
      border-radius: 10px;
      margin-top: 1rem;
      display: none;
    }}
    #result, #error {{
      margin-top: 1.35rem;
      padding: 1.1rem;
      border-radius: 10px;
      display: none;
    }}
    #error {{
      background: rgba(239, 68, 68, 0.15);
      border: 1px solid var(--bad);
      color: #fecaca;
    }}
    #result {{
      background: #0f172a;
      border: 1px solid var(--border);
    }}
    .badge {{
      display: inline-block;
      padding: 0.35rem 0.85rem;
      border-radius: 999px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-size: 0.9rem;
    }}
    .badge.damaged {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid var(--bad); }}
    .badge.undamaged {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid var(--ok); }}
    .meter {{
      height: 10px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
      margin: 0.75rem 0;
    }}
    .meter-fill {{
      height: 100%;
      background: var(--accent);
      width: 0%;
      transition: width 0.3s ease;
    }}
    .meta {{ color: var(--muted); font-size: 0.86rem; margin-top: 0.5rem; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Road Surface Damage Classifier</h1>
      <p class="subtitle">PyTorch ResNet18 binary classifier trained on RDD2022 (JPG/PNG up to {max_mb} MB).</p>

      <div class="disclaimer" role="note">
        &#9888;&#65039; {safe_disclaimer}
      </div>

      <form id="uploadForm" class="upload-box">
        <div>
          <input type="file" id="fileInput" name="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" required />
        </div>
        <button type="submit" id="submitBtn">Analyze Road Photo</button>
        <div><img id="preview" alt="Uploaded road preview" /></div>
      </form>

      <div id="error"></div>

      <div id="result">
        <div>Prediction: <span id="predBadge" class="badge"></span></div>
        <div style="margin-top:0.75rem; font-size:1.05rem;">
          Confidence: <strong id="confValue"></strong>
        </div>
        <div class="meter"><div id="confBar" class="meter-fill"></div></div>
        <div class="meta" id="probBreakdown"></div>
        <div class="meta" style="margin-top:0.7rem; color:#fde68a;" id="resultDisclaimer"></div>
      </div>
    </div>
  </div>

  <script>
    const form = document.getElementById('uploadForm');
    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('preview');
    const resultBox = document.getElementById('result');
    const errorBox = document.getElementById('error');
    const submitBtn = document.getElementById('submitBtn');

    let currentPreviewUrl = null;

    fileInput.addEventListener('change', () => {{
      const f = fileInput.files[0];
      resultBox.style.display = 'none';
      errorBox.style.display = 'none';
      if (currentPreviewUrl) {{
        URL.revokeObjectURL(currentPreviewUrl);
        currentPreviewUrl = null;
      }}
      if (f) {{
        currentPreviewUrl = URL.createObjectURL(f);
        preview.src = currentPreviewUrl;
        preview.style.display = 'inline-block';
      }} else {{
        preview.style.display = 'none';
      }}
    }});

    form.addEventListener('submit', async (e) => {{
      e.preventDefault();
      const f = fileInput.files[0];
      if (!f) return;

      errorBox.style.display = 'none';
      resultBox.style.display = 'none';
      submitBtn.disabled = true;
      submitBtn.textContent = 'Running inference...';

      const formData = new FormData();
      formData.append('file', f);

      try {{
        const resp = await fetch('/predict', {{ method: 'POST', body: formData }});
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.detail || 'Prediction failed.');
        }}
        const badge = document.getElementById('predBadge');
        badge.textContent = data.label;
        badge.className = 'badge ' + data.label;

        const pct = (data.confidence * 100).toFixed(1) + '%';
        document.getElementById('confValue').textContent = pct;
        document.getElementById('confBar').style.width = (data.confidence * 100).toFixed(1) + '%';
        document.getElementById('probBreakdown').textContent =
          `P(damaged) = ${{(data.probabilities.damaged * 100).toFixed(1)}}% | P(undamaged) = ${{(data.probabilities.undamaged * 100).toFixed(1)}}%`;
        document.getElementById('resultDisclaimer').textContent = data.disclaimer;
        resultBox.style.display = 'block';
      }} catch (err) {{
        errorBox.textContent = err.message;
        errorBox.style.display = 'block';
      }} finally {{
        submitBtn.disabled = false;
        submitBtn.textContent = 'Analyze Road Photo';
      }}
    }});
  </script>
</body>
</html>"""


def create_app(predictor: RoadDamagePredictor | None = None) -> FastAPI:
    """Create FastAPI app, allowing test injection of a lightweight predictor."""
    cfg = load_config()
    app_cfg = cfg.get("app", {})
    max_upload_mb = int(app_cfg.get("max_upload_mb", 10))
    max_upload_bytes = max_upload_mb * 1024 * 1024
    allowed_exts = {ext.lower() for ext in app_cfg.get("allowed_extensions", [".jpg", ".jpeg", ".png"])}
    disclaimer = str(app_cfg.get("disclaimer", PROTOTYPE_DISCLAIMER))

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            application.state.predictor = predictor
        else:
            try:
                application.state.predictor = RoadDamagePredictor.from_outputs(cfg=cfg)
            except FileNotFoundError as exc:
                logger.error("Model artifacts missing on startup: %s", exc)
                raise
        yield

    application = FastAPI(
        title=str(app_cfg.get("title", "Road Damage Classifier Prototype")),
        description=disclaimer,
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=_render_html_page(max_upload_mb, disclaimer))

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        loaded = getattr(request.app.state, "predictor", None) is not None
        return {
            "status": "ok",
            "model_loaded": loaded,
            "disclaimer": disclaimer,
        }

    @application.post("/predict")
    async def predict(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or ""
        ext = Path(filename).suffix.lower()
        content_type = (file.content_type or "").lower()

        if ext not in allowed_exts:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{ext or 'none'}'. Only JPG and PNG images (.jpg, .jpeg, .png) are accepted.",
            )
        if content_type and content_type not in ALLOWED_MIME_TYPES and content_type != "application/octet-stream":
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported MIME type '{content_type}'. Upload a valid JPEG or PNG image.",
            )

        raw_bytes = await file.read(max_upload_bytes + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {max_upload_mb} MB upload size limit.",
            )

        active_predictor: RoadDamagePredictor | None = getattr(request.app.state, "predictor", None)
        if active_predictor is None:
            raise HTTPException(status_code=503, detail="Inference model is not loaded.")

        try:
            return active_predictor.predict_bytes(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application


app = create_app()

