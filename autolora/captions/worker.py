"""Persistent caption worker, run with the ML interpreter (torch + transformers).

Protocol: one JSON object per line on stdin; events are JSON lines on stdout,
each prefixed with ``@@`` so library noise on stdout can't be mistaken for an
event. The model stays loaded between requests, which makes re-captioning a
single image near-instant; the parent unloads it after an idle period.
The same process also computes subject embeddings (``embed``).

This file must not import anything from the autolora package.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

FAKE = os.environ.get("AUTOLORA_FAKE_CAPTION") == "1"
_out = sys.stdout


def emit(**event) -> None:
    _out.write("@@" + json.dumps(event, ensure_ascii=False) + "\n")
    _out.flush()


def _load_rgb(path):
    """Detach decoded pixels from the file without copying an RGB preview."""
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGB":
            return image.convert("RGB")
        image.load()
        return image


class Captioner:
    def __init__(self):
        self.model = None
        self.processor = None
        self.model_path = None
        self.quantization = None
        self.supports_system = True

    # -- loading ---------------------------------------------------------------
    def load(self, model_path: str, quantization: str = "auto") -> dict:
        if self.model_path == model_path and self.quantization == quantization and (self.model or FAKE):
            return {"model": model_path, "cached": True, "quantization": self.quantization}
        self.unload()
        self.supports_system = True
        started = time.time()
        if FAKE:
            self.model_path, self.quantization = model_path, quantization
            return {"model": model_path, "seconds": 0.0, "quantization": quantization, "fake": True}
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot see a CUDA GPU. Check the NVIDIA driver, or use an "
                               "OpenAI-compatible local server (Ollama, LM Studio, llama.cpp) instead.")
        free, total = torch.cuda.mem_get_info()
        weights = sum(os.path.getsize(os.path.join(model_path, f)) for f in os.listdir(model_path)
                      if f.endswith(".safetensors"))
        if quantization == "auto":
            headroom = 2.5 * 1024**3
            if weights and weights + headroom < free:
                quantization = "none"
            elif weights and weights / 2 + headroom < free:
                quantization = "8bit"
            else:
                quantization = "4bit"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs = {"dtype": dtype, "device_map": {"": 0}, "local_files_only": True}
        if quantization in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            # Keep the vision tower in full precision: it is small and matters most for accuracy.
            skip = ["visual", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector", "lm_head"]
            if quantization == "4bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skip)
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs).eval()
        self.model_path, self.quantization = model_path, quantization
        used = torch.cuda.memory_allocated() / 1024**2
        return {"model": model_path, "seconds": round(time.time() - started, 1), "quantization": quantization,
                "vram_mb": round(used), "gpu_total_mb": round(total / 1024**2)}

    def unload(self) -> None:
        if self.model is None and self.processor is None:
            self.model_path = None
            return
        self.model = None
        self.processor = None
        self.model_path = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    # -- inference ---------------------------------------------------------------
    def _messages(self, system: str, prompt: str, include_system: bool):
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        if include_system and system:
            return [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
        merged = content[:-1] + [{"type": "text", "text": (system + "\n\n" if system else "") + prompt}]
        return [{"role": "user", "content": merged}]

    def _template(self, system, prompt):
        if self.supports_system:
            try:
                return self.processor.apply_chat_template(self._messages(system, prompt, True),
                                                          tokenize=False, add_generation_prompt=True)
            except Exception:
                self.supports_system = False
        return self.processor.apply_chat_template(self._messages(system, prompt, False),
                                                  tokenize=False, add_generation_prompt=True)

    def caption_batch(self, items, system, prompt, max_tokens, temperature) -> list[str]:
        from PIL import Image

        if FAKE:
            results = []
            for item in items:
                with Image.open(item["image"]) as image:
                    size = image.size
                digest = hashlib.sha1((prompt + item["id"]).encode()).hexdigest()[:6]
                delay = float(os.environ.get("AUTOLORA_FAKE_DELAY", "0"))
                if delay:
                    time.sleep(delay)
                results.append(f"An object on a paved road, photographed from the side in soft daylight "
                               f"({size[0]}x{size[1]} #{digest}).")
            return results
        import torch

        texts = [self._template(system, prompt)] * len(items)
        images = [_load_rgb(item["image"]) for item in items]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.model.device)
        generation = {"max_new_tokens": int(max_tokens), "do_sample": temperature > 0}
        if temperature > 0:
            generation.update(temperature=float(temperature), top_p=0.9)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.processor.batch_decode(new_tokens, skip_special_tokens=True)]

    def caption(self, request: dict) -> None:
        items = request["items"]
        batch_size = max(1, int(request.get("batch_size", 1)))
        next_batch_size = batch_size
        rid = request.get("request_id")
        index = 0
        while index < len(items):
            batch = items[index:index + batch_size]
            started = time.time()
            try:
                texts = self.caption_batch(batch, request.get("system", ""), request["prompt"],
                                           request.get("max_tokens", 320), request.get("temperature", 0.3))
                if len(texts) != len(batch):
                    raise ValueError("The model returned an incomplete caption batch.")
                elapsed = (time.time() - started) / len(batch)
                for item, text in zip(batch, texts):
                    emit(event="result", request_id=rid, id=item["id"], text=text, seconds=round(elapsed, 2))
            except Exception as exc:  # noqa: BLE001 - reported per item
                oom = "out of memory" in str(exc).lower()
                if oom:
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                if len(batch) > 1:
                    # Shrink gradually on OOM. Isolate other failures per image.
                    batch_size = len(batch) // 2 if oom else 1
                    if oom:
                        next_batch_size = batch_size
                    continue
                emit(event="result", request_id=rid, id=batch[0]["id"],
                     error=("GPU ran out of memory. Try 4-bit quantization, a smaller model, or a smaller caption "
                            "image size." if oom else f"{exc.__class__.__name__}: {exc}"))
            index += len(batch)
        emit(event="done", request_id=rid, batch_size=next_batch_size)


# Detector input scale, confidence floor, padding and whole-photo fallback.
DETECT_SIZE = 512
DETECT_SCORE = 0.25
BOX_MARGIN = 0.1
BOX_MAX_AREA = 0.9


def subject_box(boxes, scores, size, floor: float = DETECT_SCORE, margin: float = BOX_MARGIN,
                max_area: float = BOX_MAX_AREA):
    """Pad the largest visible detection within half the best usable score."""
    width, height = size
    found = []
    for (x0, y0, x1, y1), score in zip(boxes, scores):
        if score < floor:
            continue
        visible = (max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1))
        if visible[2] - visible[0] >= 16 and visible[3] - visible[1] >= 16:
            found.append((visible, score))
    if not found:
        return None
    top = max(s for _, s in found)
    x0, y0, x1, y1 = max((b for b, s in found if s >= 0.5 * top), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    pad_x, pad_y = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y)
    x1, y1 = min(float(width), x1 + pad_x), min(float(height), y1 + pad_y)
    if (x1 - x0) * (y1 - y0) >= max_area * width * height:
        return None
    return (round(x0), round(y0), round(x1), round(y1))


class Embedder:
    """Subject embeddings from a self-supervised vision model (DINOv2).

    With a detector and a query (the project's class word), the photo is first
    cropped to the detected subject so a shared background does not decide the
    match; without a confident detection the whole photo is embedded. Loaded on
    first use and kept beside the captioner; it uses the GPU when there is one
    and the CPU otherwise."""

    def __init__(self):
        self.model = None
        self.processor = None
        self.model_path = None
        self.detector = None
        self.detector_processor = None
        self.detector_path = None
        self.device = "cpu"

    def load(self, model_path: str) -> None:
        if self.model_path == model_path and (self.model is not None or FAKE):
            return
        self.model = self.processor = None
        if not FAKE:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModel.from_pretrained(model_path, local_files_only=True).to(self.device).eval()
        self.model_path = model_path

    def load_detector(self, detector_path: str) -> None:
        if self.detector_path == detector_path and (self.detector is not None or FAKE):
            return
        self.detector = self.detector_processor = None
        if not FAKE:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.detector_processor = AutoProcessor.from_pretrained(detector_path, local_files_only=True)
            self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
                detector_path, local_files_only=True).to(self.device).eval()
        self.detector_path = detector_path

    def release_detector(self) -> None:
        """Free the detector's VRAM (~0.7 GB) before a caption model loads."""
        if self.detector is None:
            return
        self.detector = self.detector_processor = self.detector_path = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def locate(self, image, query: str):
        """Crop box (x0, y0, x1, y1) of the subject named by ``query``, or None."""
        if FAKE or self.detector is None or not query:
            return None
        import torch

        inputs = self.detector_processor(images=image, text=query, return_tensors="pt",
                                         size={"shortest_edge": DETECT_SIZE, "longest_edge": round(DETECT_SIZE * 5 / 3)}
                                         ).to(self.device)
        with torch.inference_mode():
            output = self.detector(**inputs)
        found = self.detector_processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=DETECT_SCORE, text_threshold=DETECT_SCORE,
            target_sizes=[(image.height, image.width)])[0]
        return subject_box(found["boxes"].tolist(), found["scores"].tolist(), image.size)

    def cls_token(self, image):
        import torch

        # Preserve the full detected crop when resizing to the model's input scale.
        inputs = self.processor(images=image, size={"shortest_edge": 224}, do_center_crop=False,
                                return_tensors="pt").to(self.device)
        with torch.inference_mode():
            return self.model(**inputs).pooler_output[0].float().cpu().numpy()

    def vector(self, path: str, query: str = "", *, with_box=False):
        vector, box = self._encode(_load_rgb(path), query)
        return (vector, box) if with_box else vector

    def _encode(self, image, query):
        import numpy as np
        from PIL import Image

        box = self.locate(image, query)
        normalized_box = None
        if box is not None:
            left, top, right, bottom = box
            normalized_box = (left / image.width, top / image.height, right / image.width, bottom / image.height)
            image = image.crop(box)
        if FAKE:
            # Deterministic stand-in: a tiny color layout of the photo.
            pixels = np.asarray(image.resize((8, 8), Image.Resampling.BOX), dtype=np.float32)
            vector = pixels.reshape(-1) / 255.0 - 0.5
        else:
            vector = self.cls_token(image)
        norm = float(np.linalg.norm(vector))
        if not norm or not np.isfinite(vector).all():
            raise ValueError("empty embedding")
        vector = (vector / norm).astype("<f4")
        return vector, normalized_box

    def embed(self, request: dict) -> None:
        self.load(request["model_path"])
        query = ""
        if request.get("detector_path"):
            self.load_detector(request["detector_path"])
            query = request.get("query") or ""
        rid = request.get("request_id")
        items = request["items"]
        # Decode just one preview ahead. The detector and embedding models
        # stay on the main thread, with results emitted in input order.
        with ThreadPoolExecutor(max_workers=1) as pool:
            upcoming = pool.submit(_load_rgb, items[0]["image"]) if items else None
            for index, item in enumerate(items):
                current = upcoming
                if index + 1 < len(items):
                    upcoming = pool.submit(_load_rgb, items[index + 1]["image"])
                try:
                    vector, box = self._encode(current.result(), query)
                    emit(event="embedding", request_id=rid, id=item["id"], box=box,
                         vector=base64.b64encode(vector.tobytes()).decode())
                except Exception as exc:  # noqa: BLE001 - reported per item
                    emit(event="embedding", request_id=rid, id=item["id"], error=f"{exc.__class__.__name__}: {exc}")
        emit(event="done", request_id=rid)


def main() -> None:
    # Route library prints to stderr so stdout carries only protocol events.
    global _out
    _out = sys.stdout
    sys.stdout = sys.stderr
    worker = Captioner()
    embedder = Embedder()
    emit(event="ready", pid=os.getpid(), fake=FAKE, python=sys.version.split()[0])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
            op = message.get("op")
            if op == "load":
                embedder.release_detector()
                info = worker.load(message["model_path"], message.get("quantization", "auto"))
                emit(event="loaded", **info)
            elif op == "caption":
                # A subject scan may have run since the model was loaded.
                embedder.release_detector()
                worker.caption(message)
            elif op == "embed":
                embedder.embed(message)
            elif op == "unload":
                worker.unload()
                emit(event="unloaded")
            elif op == "ping":
                emit(event="pong", model=worker.model_path)
            elif op == "exit":
                worker.unload()
                break
            else:
                emit(event="error", error=f"Unknown op {op!r}")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            emit(event="error", op=locals().get("op"), error=f"{exc.__class__.__name__}: {exc}")


if __name__ == "__main__":
    main()
