"""Local multimodal AI client plumbing for ExpenseAI."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence

from flask import Flask, current_app
from json_repair import repair_json
from PIL import Image

import torch
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from transformers import (
    AutoModelForCausalLM,
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
)

try:  # pragma: no cover - optional dependency for PDF rendering
    import fitz  # type: ignore
except ImportError as exc:  # pragma: no cover - import deferred to runtime
    fitz = None  # type: ignore[assignment]
    _PDF_IMPORT_ERROR = exc
else:  # pragma: no cover - runtime only
    _PDF_IMPORT_ERROR = None

try:  # pragma: no cover - optional dependency for embeddings
    from sentence_transformers import SentenceTransformer
except ImportError as exc:  # pragma: no cover - import deferred to runtime
    SentenceTransformer = None  # type: ignore[assignment]
    _EMBED_IMPORT_ERROR = exc
else:  # pragma: no cover - runtime only
    _EMBED_IMPORT_ERROR = None

DEFAULT_VISION_MODEL = "llava-hf/llava-phi-3-mini-v1.1"
DEFAULT_TEXT_MODEL = "microsoft/Phi-3-mini-128k-instruct"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FinvelaRateLimitError(RuntimeError):
    """Retained for compatibility; local models do not enforce rate limits."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class LocalFileResource:
    """Lightweight handle around a locally stored document."""

    path: Path
    mime_type: str
    _page_count: Optional[int] = field(default=None, init=False, repr=False)
    _image_cache: List[Image.Image] | None = field(default=None, init=False, repr=False)

    def page_count(self) -> int:
        if self._page_count is None:
            self._page_count = _count_document_pages(self.path, self.mime_type)
        return self._page_count

    def get_images(self, limit: Optional[int] = None) -> List[Image.Image]:
        if limit is not None and limit <= 0:
            return []
        cache = self._image_cache
        if cache is not None and (limit is None or len(cache) >= (limit or 0)):
            subset = cache if limit is None else cache[:limit]
            return [img.copy() for img in subset]
        images = _render_document_images(self.path, self.mime_type, limit)
        if limit is None:
            self._image_cache = [img.copy() for img in images]
            return [img.copy() for img in self._image_cache]
        if self._image_cache is None and images:
            self._image_cache = [img.copy() for img in images]
        return [img.copy() for img in images]


@dataclass
class _VisionBundle:
    model: AutoModelForVision2Seq
    processor: AutoProcessor


@dataclass
class _TextBundle:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer


class LocalGenerateContentResponse:
    """Adapter mirroring the legacy Generative AI response surface."""

    def __init__(self, text: str) -> None:
        self.text = text
        part = SimpleNamespace(text=text)
        content = SimpleNamespace(parts=[part])
        self._candidates = [SimpleNamespace(content=content)]

    @property
    def candidates(self) -> List[SimpleNamespace]:
        return self._candidates


class LocalModelManager:
    """Singleton coordinating shared model state across the app."""

    def __init__(
        self,
        *,
        vision_model_name: str,
        text_model_name: str,
        embedding_model_name: str,
        device: str = "cpu",
        hf_token: Optional[str] = None,
    ) -> None:
        self.default_vision_model = vision_model_name or DEFAULT_VISION_MODEL
        self.default_text_model = text_model_name or DEFAULT_TEXT_MODEL
        self.default_embedding_model = embedding_model_name or DEFAULT_EMBEDDING_MODEL
        self.device = torch.device(device)
        self._hf_token: Optional[str] = None
        self._hf_auth_kwargs: Dict[str, Any] = {}
        self._hf_sentence_kwargs: Dict[str, Any] = {}
        self.set_hf_token(hf_token)

        self._vision_lock = threading.Lock()
        self._text_lock = threading.Lock()
        self._embed_lock = threading.Lock()

        self._vision_models: dict[str, _VisionBundle] = {}
        self._text_models: dict[str, _TextBundle] = {}
        self._embedding_models: dict[str, Any] = {}

    def set_hf_token(self, token: Optional[str]) -> None:
        token = token or None
        if token == self._hf_token:
            return
        self._hf_token = token
        if token:
            self._hf_auth_kwargs = {"token": token}
            self._hf_sentence_kwargs = {"use_auth_token": token}
        else:
            self._hf_auth_kwargs = {}
            self._hf_sentence_kwargs = {}

    # Vision -----------------------------------------------------------------
    def _load_vision_bundle(self, model_name: Optional[str] = None) -> _VisionBundle:
        target = model_name or self.default_vision_model
        with self._vision_lock:
            bundle = self._vision_models.get(target)
            if bundle is not None:
                return bundle
            try:
                processor = AutoProcessor.from_pretrained(
                    target,
                    trust_remote_code=True,
                    **self._hf_auth_kwargs,
                )
                model = AutoModelForVision2Seq.from_pretrained(
                    target,
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                    **self._hf_auth_kwargs,
                )
            except (RepositoryNotFoundError, GatedRepoError, OSError) as exc:
                raise RuntimeError(
                    "Unable to download Hugging Face vision model '" f"{target}" "'. "
                    "Ensure your environment is authenticated (e.g. run "
                    "`py -m huggingface_hub login`, export HUGGINGFACE_HUB_TOKEN, or "
                    "configure it in your .env file) and that you have accepted the "
                    "model's access terms."
                ) from exc
            model.to(self.device)
            model.eval()
            bundle = _VisionBundle(model=model, processor=processor)
            self._vision_models[target] = bundle
            return bundle

    # Text -------------------------------------------------------------------
    def _load_text_bundle(self, model_name: Optional[str] = None) -> _TextBundle:
        target = model_name or self.default_text_model
        with self._text_lock:
            bundle = self._text_models.get(target)
            if bundle is not None:
                return bundle
            tokenizer = AutoTokenizer.from_pretrained(
                target,
                trust_remote_code=True,
                **self._hf_auth_kwargs,
            )
            model = AutoModelForCausalLM.from_pretrained(
                target,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                **self._hf_auth_kwargs,
            )
            model.to(self.device)
            model.eval()
            bundle = _TextBundle(model=model, tokenizer=tokenizer)
            self._text_models[target] = bundle
            return bundle

    # Embeddings --------------------------------------------------------------
    def _load_embedding_model(
        self,
        model_name: Optional[str] = None,
    ) -> Any:
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is not installed; cannot compute embeddings",
            ) from _EMBED_IMPORT_ERROR
        target = model_name or self.default_embedding_model
        with self._embed_lock:
            model = self._embedding_models.get(target)
            if model is not None:
                return model
            model = SentenceTransformer(
                target,
                device=str(self.device),
                **self._hf_sentence_kwargs,
            )
            self._embedding_models[target] = model
            return model

    # Public surface ---------------------------------------------------------
    def ensure_warm(self) -> None:
        """Eagerly load the default text model to validate installation."""
        self._load_text_bundle()

    def generate(
        self,
        prompt: str,
        *,
        images: Optional[Sequence[Image.Image]] = None,
        model_name: Optional[str] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str:
        if images:
            return self._generate_with_vision(
                prompt,
                images=images,
                model_name=model_name,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
        return self._generate_text_only(
            prompt,
            model_name=model_name,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    def _generate_with_vision(
        self,
        prompt: str,
        *,
        images: Sequence[Image.Image],
        model_name: Optional[str],
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        bundle = self._load_vision_bundle(model_name)
        inputs = bundle.processor(text=prompt, images=list(images), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        do_sample = temperature > 0
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": do_sample,
        }
        tokenizer = getattr(bundle.processor, "tokenizer", None)
        if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
            generation_kwargs.setdefault("pad_token_id", tokenizer.eos_token_id)
        with torch.no_grad():
            output_ids = bundle.model.generate(**inputs, **generation_kwargs)
        decoded = bundle.processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return _clean_generation(decoded, prompt)

    def _generate_text_only(
        self,
        prompt: str,
        *,
        model_name: Optional[str],
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        bundle = self._load_text_bundle(model_name)
        inputs = bundle.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        do_sample = temperature > 0
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": do_sample,
            "pad_token_id": bundle.tokenizer.eos_token_id,
        }
        with torch.no_grad():
            output_ids = bundle.model.generate(**inputs, **generation_kwargs)
        decoded = bundle.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return _clean_generation(decoded, prompt)

    def embed_text(self, text: str, *, model_name: Optional[str] = None) -> List[float]:
        model = self._load_embedding_model(model_name)
        vector = model.encode(
            [text],
            convert_to_numpy=False,
            normalize_embeddings=True,
        )[0]
        return [float(value) for value in vector]


class LocalGenerativeModel:
    """Compatibility layer providing the legacy client interface."""

    def __init__(
        self,
        *,
        manager: LocalModelManager,
        app: Flask,
        model_name: Optional[str] = None,
        system_instruction: Optional[str] = None,
        default_temperature: Optional[float] = None,
        default_max_tokens: Optional[int] = None,
    ) -> None:
        self._manager = manager
        self._app = app
        self._model_name = model_name
        self._system_instruction = system_instruction
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

    def generate_content(
        self,
        contents: Sequence[Dict[str, Any]],
        *,
        generation_config: Optional[Dict[str, Any]] = None,
        request_options: Optional[Dict[str, Any]] = None,
    ) -> LocalGenerateContentResponse:
        del request_options  # unused for local inference
        app = self._app
        temperature = _coalesce(
            generation_config.get("temperature") if generation_config else None,
            self._default_temperature,
            app.config.get("AI_TEMPERATURE"),
            0.2,
        )
        max_tokens = _coalesce(
            generation_config.get("max_output_tokens") if generation_config else None,
            self._default_max_tokens,
            app.config.get("AI_MAX_OUTPUT_TOKENS"),
            1024,
        )

        prompt_segments: List[str] = []
        images: List[Image.Image] = []

        if self._system_instruction:
            prompt_segments.append(self._system_instruction)

        for entry in contents:
            parts: Iterable[Any] = entry.get("parts", [])  # type: ignore[assignment]
            for part in parts:
                if isinstance(part, LocalFileResource):
                    max_pages = app.config.get("AI_MAX_IMAGE_PAGES")
                    images.extend(part.get_images(limit=max_pages))
                elif isinstance(part, dict) and "text" in part:
                    prompt_segments.append(str(part["text"]))
                elif isinstance(part, str):
                    prompt_segments.append(part)

        prompt = "\n\n".join(segment.strip() for segment in prompt_segments if segment and segment.strip())
        generated = self._manager.generate(
            prompt,
            images=images or None,
            model_name=self._model_name,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        return LocalGenerateContentResponse(generated)


_MANAGER: LocalModelManager | None = None
_MANAGER_LOCK = threading.Lock()


def _get_manager(app: Flask | None = None) -> LocalModelManager:
    global _MANAGER
    app = app or current_app
    with _MANAGER_LOCK:
        if _MANAGER is None:
            vision_model = app.config.get("FINVELA_MODEL") or DEFAULT_VISION_MODEL
            text_model = app.config.get("AI_TEXT_MODEL") or DEFAULT_TEXT_MODEL
            embed_model = app.config.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
            device = app.config.get("AI_DEVICE", "cpu")
            hf_token = app.config.get("HUGGINGFACE_HUB_TOKEN")
            _MANAGER = LocalModelManager(
                vision_model_name=vision_model,
                text_model_name=text_model,
                embedding_model_name=embed_model,
                device=device,
                hf_token=hf_token,
            )
    return _MANAGER


def get_client(app: Flask | None = None) -> LocalModelManager:
    """Return the shared LocalModelManager instance."""
    return _get_manager(app)


def build_model(model_name: str, *, app: Flask | None = None, **kwargs: Any) -> LocalGenerativeModel:
    """Create a chat-compatible model wrapper."""
    app = app or current_app
    manager = _get_manager(app)
    system_instruction = kwargs.pop("system_instruction", None)
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_new_tokens", None)
    return LocalGenerativeModel(
        manager=manager,
        app=app,
        model_name=model_name or manager.default_vision_model,
        system_instruction=system_instruction,
        default_temperature=temperature,
        default_max_tokens=max_tokens,
    )


def upload_file(path: str, mime_type: str, *, app: Flask | None = None) -> LocalFileResource:
    """Validate and stage a file for local processing."""
    app = app or current_app
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Invoice source file not found: {file_path}")
    app.logger.debug("Prepared document for local AI processing", extra={"path": str(file_path), "mime_type": mime_type})
    return LocalFileResource(path=file_path, mime_type=mime_type)


def parse_invoice(
    file_ref: LocalFileResource,
    *,
    model_name: str,
    max_pages: int,
    app: Flask | None = None,
) -> Dict[str, Any]:
    """Run the multimodal model against a document and return structured JSON."""
    app = app or current_app
    manager = _get_manager(app)
    max_tokens = int(app.config.get("AI_MAX_OUTPUT_TOKENS", 2048))
    temperature = float(app.config.get("AI_TEMPERATURE", 0.1))
    limited_images = file_ref.get_images(limit=max_pages)
    prompt = SYSTEM_PROMPT_TEMPLATE.replace("{{MAX_PAGES}}", str(max_pages))
    raw_text = manager.generate(
        prompt,
        images=limited_images,
        model_name=model_name or manager.default_vision_model,
        max_new_tokens=max_tokens,
        temperature=temperature,
    )
    payload = _extract_json_payload(raw_text)
    if not payload:
        app.logger.warning(
            "invoice.parse.fallback",
            extra={"path": str(file_ref.path)},
        )
        payload = _empty_invoice_payload(pages=len(limited_images) or file_ref.page_count())
    return payload


def healthcheck(app: Flask | None = None) -> Dict[str, Any]:
    """Confirm the local models can be loaded."""
    app = app or current_app
    status = {
        "has_api_key": True,  # retained for template compatibility
        "client_ok": False,
        "error": None,
        "model_name": None,
    }
    try:
        manager = _get_manager(app)
        manager.ensure_warm()
        status["client_ok"] = True
        status["model_name"] = manager.default_vision_model
    except Exception as exc:  # pragma: no cover - runtime safeguard
        status["error"] = str(exc)
    return status


def embed_content(
    *,
    content: str,
    model_name: str,
    task_type: str | None = None,
    app: Flask | None = None,
    request_options: Dict[str, Any] | None = None,
) -> Any:
    """Produce a dense vector embedding using a local sentence transformer."""
    del task_type, request_options
    app = app or current_app
    manager = _get_manager(app)
    vector = manager.embed_text(content, model_name=model_name)
    return {"embedding": vector}


SYSTEM_PROMPT_TEMPLATE = """You are an expert invoice parser. Read the attached invoice (PDF/Image) and return STRICT JSON only.
Rules:
- Detect and normalize: invoice_no, invoice_date (ISO YYYY-MM-DD), vendor_gst, company_gst, currency (ISO 4217), subtotal, tax_total, grand_total.
- Extract line_items[] with: line_no, description_raw, hsn_sac (string or null), qty (number), unit_price (number), gst_rate (percent number), line_subtotal, line_tax, line_total, confidence (0–1).
- Include per_field_confidence between 0 and 1 for ALL header fields and EACH line item.
- If a value is missing or ambiguous, set it to null but still provide a reasonable confidence <= 0.5.
- Limit to the first {{MAX_PAGES}} pages if the file is longer.
- Derive advanced analysis covering duplicates, GST validation, HSN/SAC rate compliance, arithmetic checks, and AI-grounded market price benchmarking. Flag issues clearly.
- Estimate overall extraction accuracy (target >=100% when data quality permits).
- No extra commentary; respond with JSON ONLY matching this schema (use null instead of omitting fields when unknown):
{
    "header": {
        "invoice_no": "...", "invoice_date": "YYYY-MM-DD", "vendor_gst": "...", "company_gst": "...",
        "currency": "INR|USD|...", "subtotal": number|null, "tax_total": number|null, "grand_total": number|null,
        "per_field_confidence": {
            "invoice_no": 0.0-1.0, "invoice_date": 0.0-1.0, "vendor_gst": 0.0-1.0, "company_gst": 0.0-1.0,
            "currency": 0.0-1.0, "subtotal": 0.0-1.0, "tax_total": 0.0-1.0, "grand_total": 0.0-1.0
        }
    },
    "line_items": [
        {
            "line_no": 1, "description_raw": "...", "hsn_sac": "..."|null,
            "qty": number|null, "unit_price": number|null, "gst_rate": number|null,
            "line_subtotal": number|null, "line_tax": number|null, "line_total": number|null,
            "confidence": 0.0-1.0
        }
    ],
    "analysis": {
        "estimated_accuracy": 0.0-1.0|null,
        "duplicate_check": {
            "status": "clear|possible|flagged",
            "confidence": 0.0-1.0|null,
            "matches": [
                {"invoice_reference": "...", "similarity": 0.0-1.0|null, "reason": "..."}
            ],
            "rationale": "..."
        },
        "gst_validation": {
            "vendor": {"gst_number": "...", "valid": true|false|null, "confidence": 0.0-1.0|null, "source": "gst_portal|unverified|third_party", "detail": "..."},
            "company": {"gst_number": "...", "valid": true|false|null, "confidence": 0.0-1.0|null, "source": "gst_portal|unverified|third_party", "detail": "..."}
        },
        "hsn_rate_check": {
            "status": "aligned|mismatch|unknown",
            "confidence": 0.0-1.0|null,
            "violations": [
                {"line_no": 1, "billed_rate": number|null, "expected_rate": number|null, "description": "..."}
            ]
        },
        "arithmetic_check": {
            "passes": true|false|null,
            "confidence": 0.0-1.0|null,
            "discrepancies": [
                {"field": "subtotal", "expected": number|null, "actual": number|null, "difference": number|null, "note": "..."}
            ],
            "recomputed_totals": {"subtotal": number|null, "tax_total": number|null, "grand_total": number|null}
        },
        "price_outlier_check": {
            "confidence": 0.0-1.0|null,
            "method": "ai_grounding|historical|unknown",
            "outliers": [
                {"line_no": 1, "description": "...", "billed_price": number|null, "market_average": number|null, "delta_percent": number|null, "confidence": 0.0-1.0|null}
            ]
        }
    },
    "pages_parsed": number
}
"""


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        return value
    return None


def _clean_generation(raw_text: str, prompt: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return text
    if prompt:
        prompt_trimmed = prompt.strip()
        if text.startswith(prompt_trimmed):
            text = text[len(prompt_trimmed) :].strip()
    lower = text.lower()
    for marker in ("assistant:", "response:", "answer:"):
        idx = lower.rfind(marker)
        if idx != -1 and idx > len(text) * 0.25:
            text = text[idx + len(marker) :].strip()
            break
    return text


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    if not raw_text:
        return {}
    candidate = raw_text.strip()
    attempt_order = [candidate]
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        attempt_order.append(candidate[start : end + 1])
    for item in attempt_order:
        try:
            return json.loads(item)
        except json.JSONDecodeError:
            try:
                repaired = repair_json(item)
                return json.loads(repaired)
            except Exception:
                continue
    return {}


def _empty_invoice_payload(*, pages: int) -> Dict[str, Any]:
    per_field_conf = {
        "invoice_no": 0.0,
        "invoice_date": 0.0,
        "vendor_gst": 0.0,
        "company_gst": 0.0,
        "currency": 0.0,
        "subtotal": 0.0,
        "tax_total": 0.0,
        "grand_total": 0.0,
    }
    return {
        "header": {
            "invoice_no": None,
            "invoice_date": None,
            "vendor_gst": None,
            "company_gst": None,
            "currency": None,
            "subtotal": None,
            "tax_total": None,
            "grand_total": None,
            "per_field_confidence": per_field_conf,
        },
        "line_items": [],
        "analysis": {
            "estimated_accuracy": 0.0,
            "duplicate_check": {
                "status": "unknown",
                "confidence": 0.0,
                "matches": [],
                "rationale": "Model fallback response",
            },
            "gst_validation": {
                "vendor": {
                    "gst_number": None,
                    "valid": None,
                    "confidence": 0.0,
                    "source": "unverified",
                    "detail": "Model fallback response",
                },
                "company": {
                    "gst_number": None,
                    "valid": None,
                    "confidence": 0.0,
                    "source": "unverified",
                    "detail": "Model fallback response",
                },
            },
            "hsn_rate_check": {
                "status": "unknown",
                "confidence": 0.0,
                "violations": [],
            },
            "arithmetic_check": {
                "passes": None,
                "confidence": 0.0,
                "discrepancies": [],
                "recomputed_totals": {
                    "subtotal": None,
                    "tax_total": None,
                    "grand_total": None,
                },
            },
            "price_outlier_check": {
                "confidence": 0.0,
                "method": "unknown",
                "outliers": [],
            },
        },
        "pages_parsed": pages,
    }


def _render_document_images(path: Path, mime_type: str, limit: Optional[int]) -> List[Image.Image]:
    if limit is not None and limit <= 0:
        return []
    suffix = path.suffix.lower()
    max_pages = limit if limit is not None and limit > 0 else None
    images: List[Image.Image] = []
    if mime_type == "application/pdf" or suffix == ".pdf":
        if fitz is None:
            raise RuntimeError(
                "PDF support requires the 'pymupdf' package",
            ) from _PDF_IMPORT_ERROR
        document = fitz.open(path)
        try:
            for page_index, page in enumerate(document):
                pix = page.get_pixmap(dpi=180)
                mode = "RGBA" if pix.alpha else "RGB"
                image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
                if mode == "RGBA":
                    image = image.convert("RGB")
                images.append(_prepare_image(image))
                if max_pages is not None and len(images) >= max_pages:
                    break
        finally:
            document.close()
    else:
        with Image.open(path) as raw_image:
            image = raw_image.convert("RGB")
            images.append(_prepare_image(image))
    return images


def _count_document_pages(path: Path, mime_type: str) -> int:
    suffix = path.suffix.lower()
    if mime_type == "application/pdf" or suffix == ".pdf":
        if fitz is None:
            raise RuntimeError(
                "PDF support requires the 'pymupdf' package",
            ) from _PDF_IMPORT_ERROR
        document = fitz.open(path)
        try:
            return document.page_count
        finally:
            document.close()
    return 1


def _prepare_image(image: Image.Image, max_dim: int = 2048) -> Image.Image:
    copy = image.copy()
    width, height = copy.size
    if max(width, height) > max_dim:
        copy.thumbnail((max_dim, max_dim), Image.LANCZOS)
    return copy


__all__ = [
    "FinvelaRateLimitError",
    "LocalFileResource",
    "build_model",
    "embed_content",
    "get_client",
    "healthcheck",
    "parse_invoice",
    "SYSTEM_PROMPT_TEMPLATE",
    "upload_file",
]
