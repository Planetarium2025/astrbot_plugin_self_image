# -*- coding: utf-8 -*-
"""self_image_memory 本地图像判别模块。

用一组预设形象图作为参照，本地编码新图并与缓存向量计算余弦相似度，
判断用户发来的图片是不是机器人自己。

0 token 说明：
- 预设形象图只在建立索引时编码一次，向量缓存到磁盘；
- 新图只编码这一张，全程本地模型，ONNX 优先、PyTorch 兜底，不调用云端视觉 API；
- 只有命中且开启注入时，才往上下文写一句判定。

依赖与降级：
- 需要 onnxruntime、transformers、PIL、numpy 以及一个 CLIP 权重；
- 任一环节不可用时函数返回未判定，不影响正常聊天。

本模块不依赖 AstrBot，只依赖标准库与可选第三方库，方便单独测试。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 常量与默认值
# ---------------------------------------------------------------------------
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
EMBED_CACHE_VERSION = 1

DEFAULT_MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"
# 相似度阈值基于参考图库校准：
# 参考图彼此相似度下限约 0.90，普通外图相似度上限约 0.78。
# borderline 取 0.86，高于外图上限、低于参考图下限并留余量；
# confident 取 0.90，与参考图下限对齐。换模型或换图库后建议重新校准。
DEFAULT_CONFIDENT_THRESHOLD = 0.90
DEFAULT_BORDERLINE_THRESHOLD = 0.86
DEFAULT_ALBUM_SIZE = 512
DEFAULT_IMAGE_SIDE = 336


# ---------------------------------------------------------------------------
# 纯函数层（便于测试）
# ---------------------------------------------------------------------------
def is_supported_image(filename: str) -> bool:
    """文件名是否是支持的图片后缀。"""
    name = str(filename or "").strip().lower()
    return any(name.endswith(ext) for ext in IMAGE_EXTENSIONS)


def sha1_hex(data: bytes) -> str:
    """图片内容哈希：同一张图只判别一次（L0 缓存）。"""
    return hashlib.sha1(data or b"").hexdigest()


def decode_data_url(url: str) -> bytes:
    """把 data:image/png;base64 形式的 data URL 解成字节；不是 data URL 时返回空。"""
    import base64

    text = str(url or "").strip()
    if not text.startswith("data:"):
        return b""
    if "," not in text:
        return b""
    head, _, payload = text.partition(",")
    if "base64" not in head.lower():
        return b""
    try:
        return base64.b64decode(payload, validate=False)
    except Exception:  # noqa: BLE001
        return b""


def image_bytes_from_any(source: Any) -> bytes:
    """
    尽量把各种形态的图片来源变成字节（纯函数，便于测试）：
      - bytes / bytearray           -> 原样
      - data URL（data:image/...;base64,...） -> 解码
      - 本地文件路径                -> 读文件
      - http(s) URL                 -> 返回空（由调用方决定要不要下载）
    失败一律返回空 bytes，不抛异常。
    """
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if not isinstance(source, str):
        return b""
    text = source.strip()
    if not text:
        return b""
    if text.startswith("data:"):
        return decode_data_url(text)
    if text.lower().startswith(("http://", "https://")):
        return b""
    if text.lower().startswith("file://"):
        text = text[7:]
    try:
        if os.path.isfile(text):
            with open(text, "rb") as fp:
                return fp.read()
    except Exception:  # noqa: BLE001
        return b""
    return b""


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """两向量的余弦相似度（已归一化的向量就是点积）；长度不一致返回 0。"""
    try:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b):
            fx = float(x)
            fy = float(y)
            dot += fx * fy
            na += fx * fx
            nb += fy * fy
        if na <= 0 or nb <= 0:
            return 0.0
        return dot / ((na ** 0.5) * (nb ** 0.5))
    except (TypeError, ValueError):
        return 0.0


def best_match(
    vector: List[float], samples: List[Tuple[str, List[float]]]
) -> Tuple[str, float]:
    """在一组参考向量里找最相似的一个，返回 (名字, 相似度)。没有样本返回 ("", 0.0)。"""
    best_name = ""
    best_score = 0.0
    for name, ref in samples or []:
        score = cosine_similarity(vector, ref)
        if score > best_score:
            best_name, best_score = str(name), score
    return best_name, best_score


def classify_similarity(
    score: float,
    confident: float = DEFAULT_CONFIDENT_THRESHOLD,
    borderline: float = DEFAULT_BORDERLINE_THRESHOLD,
) -> str:
    """
    把相似度变成三档结论（纯函数，便于测试）：
      >= confident            -> "self"      （确信是它自己）
      >= borderline           -> "maybe"     （像，但没把握）
      <  borderline           -> "not_self"  （不是它）
    """
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "not_self"
    try:
        hi = float(confident)
    except (TypeError, ValueError):
        hi = DEFAULT_CONFIDENT_THRESHOLD
    try:
        lo = float(borderline)
    except (TypeError, ValueError):
        lo = DEFAULT_BORDERLINE_THRESHOLD
    if lo > hi:
        lo = hi
    if value >= hi:
        return "self"
    if value >= lo:
        return "maybe"
    return "not_self"


def render_self_image_note(
    verdict: str,
    ref_name: str = "",
    score: float = 0.0,
    bot_name: str = "机器人",
    asked: bool = False,
) -> str:
    """生成注入上下文的判定句，纯函数，便于测试。

    - self：明确告诉模型这是它自己，别反问别否认；
    - maybe：提示可能是但不确定，要求别说死、不做外貌比对；
    - not_self：默认不含判定，只给评价图片的指令；只有对方直接问是不是它时才否定。
    """
    v = str(verdict or "").strip().lower()
    name = str(bot_name or "机器人")
    if v == "self":
        tail = (
            "回答时可以直接认下来。"
            if asked
            else "如果你正好在回应这张图，可以自然承认是自己。"
        )
        ref_part = f"（{ref_name}）" if ref_name else ""
        return (
            f"（图像判定：这张图是{name}自己，与预设形象图库最接近的一张"
            f"{ref_part}相似度 {score:.2f}。{tail}"
            f"不要反问用户“这是我吗”，也不要否认。）"
        )
    if v == "maybe":
        # 不写「像你」，避免模型逐条比对五官；只说可能是、别断言。
        return (
            "（系统提示：这张图可能是你的形象图（相似度 "
            f"{score:.2f}），但没有把握。"
            "可以自然回应；不要断言这一定是你，也不要说「不是我」「不像我」，"
            "不要在回复里比对发色、瞳色这些细节。按图片内容说一两句就好。）"
        )
    # not_self：默认只注入评价指令，不含判定与相似度，避免把话题引到澄清自己上；
    # 只有对方直接问「这是你吗」时才给出否定。
    if not asked:
        return (
            "（有人发了张图给你——就这张图本身说一句话：看到了什么、氛围如何、"
            "好不好笑、画得怎么样。不用把它和你自己扯上关系。）"
        )
    return (
        f"（对方在问这张图是不是{name}——不是。平实地否认一句就好，"
        f"别反问从哪找的，也别借题发挥。）"
    )


def describe_index(meta: Dict[str, Any]) -> str:
    """把索引元信息转成可读文本，给指令回显用。"""
    if not meta:
        return "尚未建立索引"
    refs = meta.get("refs") or []
    built = meta.get("built_at")
    when = ""
    try:
        when = time.strftime("%m-%d %H:%M", time.localtime(float(built)))
    except (TypeError, ValueError):
        when = ""
    model = str(meta.get("model") or "")
    backend = str(meta.get("backend") or "")
    return (
        f"{len(refs)} 张参考图"
        + (f"，模型 {model}" if model else "")
        + (f"，后端 {backend}" if backend else "")
        + (f"，建立于 {when}" if when else "")
    )


# ---------------------------------------------------------------------------
# 图像预处理（不依赖 torchvision，只用 PIL + numpy）
# ---------------------------------------------------------------------------
def preprocess_for_clip(
    data: bytes,
    side: int = DEFAULT_IMAGE_SIDE,
    mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
    std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
) -> Any:
    """
    把图片字节转成 CLIP 输入张量（NCHW，float32，已归一化），纯 numpy 实现：
      - 等比缩放到短边 = side，再中心裁剪成 side×side；
      - RGB、/255、按 mean/std 归一化。
    需要 PIL + numpy；不可用时返回 None。
    """
    try:
        from PIL import Image
        import numpy as np
    except Exception:  # noqa: BLE001
        return None
    try:
        with Image.open(io.BytesIO(data or b"")) as img:
            img = img.convert("RGB")
            size = max(32, int(side))
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            scale = size / float(min(w, h))
            new_w = max(size, int(round(w * scale)))
            new_h = max(size, int(round(h * scale)))
            img = img.resize((new_w, new_h), Image.BICUBIC)
            left = max(0, (new_w - size) // 2)
            top = max(0, (new_h - size) // 2)
            img = img.crop((left, top, left + size, top + size))
            arr = np.asarray(img, dtype="float32") / 255.0
        mean_arr = np.asarray(mean, dtype="float32").reshape(1, 1, 3)
        std_arr = np.asarray(std, dtype="float32").reshape(1, 1, 3)
        arr = (arr - mean_arr) / std_arr
        arr = np.transpose(arr, (2, 0, 1))          # HWC -> CHW
        return arr[None, ...]                        # 加 batch 维度
    except Exception:  # noqa: BLE001
        return None


def normalize_vector(vector: Any) -> List[float]:
    """把向量 L2 归一化并转成 float 列表（失败返回空列表）。"""
    try:
        import numpy as np

        arr = np.asarray(vector, dtype="float32").reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm <= 0:
            return []
        return [float(x) for x in (arr / norm)]
    except Exception:  # noqa: BLE001
        return []


def default_models_dir() -> str:
    """权重/ONNX 模型的默认目录：插件数据目录下的 data/models。"""
    base = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "models"
    )
    for candidate in (
        base,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return base


def model_local_dir(model_id: str) -> str:
    """某个模型在本地的权重目录：data/models/<模型名最后一段>。"""
    tail = str(model_id or "").strip().replace("\\", "/").split("/")[-1]
    if not tail:
        return ""
    return os.path.join(default_models_dir(), tail)


def looks_like_model_dir(path: str) -> bool:
    """这个目录是不是一个"能直接加载"的 transformers 权重目录。"""
    try:
        if not path or not os.path.isdir(path):
            return False
        names = set(os.listdir(path))
        if "config.json" not in names:
            return False
        has_weights = any(
            n.endswith((".bin", ".safetensors", ".onnx")) or n == "model.safetensors.index.json"
            for n in names
        )
        return bool(has_weights)
    except Exception:  # noqa: BLE001
        return False


def download_model_from_mirror(
    model_id: str,
    target_dir: str,
    mirror_url: str = "",
    allow_patterns: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """从镜像站下载模型权重到目标目录，同步耗时，请在 executor 里调用。

    直连 huggingface.co 不通时，可通过镜像站（默认 https://hf-mirror.com）下载，
    权重落到本地后后续加载不再需要网络。
    返回 (是否成功, 说明文本)，异常转成说明文本，不抛出。
    """
    mid = str(model_id or "").strip()
    target = str(target_dir or "").strip()
    if not mid or not target:
        return False, "缺少模型名或目标目录"
    if looks_like_model_dir(target):
        return True, f"本地已有可用权重：{target}"
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return False, f"huggingface_hub 不可用：{exc}"
    mirror = str(mirror_url or "").strip().rstrip("/")
    old_endpoint = os.environ.get("HF_ENDPOINT")
    try:
        if mirror:
            os.environ["HF_ENDPOINT"] = mirror
        os.makedirs(target, exist_ok=True)
        snapshot_download(
            repo_id=mid,
            local_dir=target,
            allow_patterns=list(
                allow_patterns
                or ["*.json", "*.txt", "*.bin", "*.safetensors", "*.model"]
            ),
            ignore_patterns=["*.h5", "*.msgpack", "flax*", "tf_*", "*.onnx", "*.ot"],
            max_workers=4,
        )
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"下载失败（{type(exc).__name__}）：{str(exc)[:200]}。"
            f"可在服务器上手动下载 {mid} 后放到：{target}"
        )
    finally:
        if mirror:
            if old_endpoint is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = old_endpoint
    if looks_like_model_dir(target):
        return True, f"已下载到本地：{target}"
    return False, f"下载完成但目录里没有可用权重：{target}"


# ---------------------------------------------------------------------------
# 本地编码器：ONNX 优先，PyTorch 兜底
# ---------------------------------------------------------------------------
_LOAD_LOCK = threading.Lock()


class ClipEncoder:
    """本地 CLIP 图像编码器，懒加载：
      - 优先使用 ONNX（onnxruntime，CPU 也够快、内存占用低）；
      - 没有 ONNX 就用 transformers 的 PyTorch 模型；
      - 都没有 / 权重缺失 -> available=False，调用方直接跳过判别。
    绝不联网重试、绝不抛异常给上层：任何失败都只记在 self.last_error。
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        local_files_only: bool = False,
        local_dir: str = "",
        mirror_url: str = "",
    ):
        self.model_id = str(model_id or DEFAULT_MODEL_ID)
        self.local_files_only = bool(local_files_only)
        self.local_dir = str(local_dir or "")
        self.mirror_url = str(mirror_url or "")
        self.available = False
        self.backend = ""
        self.last_error = ""
        self.download_hint = ""
        self._session = None            # onnxruntime session
        self._input_name = ""
        self._torch_model = None
        self._processor = None
        self._dim = 0

    # -------- 加载 --------
    def load(self) -> bool:
        if self.available:
            return True
        with _LOAD_LOCK:
            if self.available:
                return True
            if self._try_load_onnx():
                return True
            if self._try_load_torch():
                return True
            if not self.last_error:
                self.last_error = "没有可用的本地图像模型（缺少 ONNX 权重或 transformers 模型）"
            return False

    def _try_load_onnx(self) -> bool:
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"onnxruntime 不可用：{exc}"
            return False
        path = self._find_onnx_path()
        if not path:
            self.last_error = "未找到本地 ONNX 图像编码模型"
            return False
        try:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            inputs = sess.get_inputs()
            if not inputs:
                return False
            self._session = sess
            self._input_name = inputs[0].name
            self.backend = "onnx"
            self.available = True
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"ONNX 模型加载失败：{exc}"
            return False

    def _find_onnx_path(self) -> str:
        """在几个约定位置找 ONNX 模型：data/models/*.onnx。"""
        bases = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "models"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "models"),
        ]
        for base in bases:
            try:
                if not os.path.isdir(base):
                    continue
                for name in sorted(os.listdir(base)):
                    if name.lower().endswith(".onnx"):
                        return os.path.join(base, name)
            except Exception:  # noqa: BLE001
                continue
        return ""

    def _try_load_torch(self) -> bool:
        try:
            import torch  # type: ignore  # noqa: F401
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"transformers/torch 不可用：{exc}"
            return False
        # 加载来源优先级：
        #   1) 配置指定的本地目录（默认 data/models/<模型名>，可用 selfimage download 下载）
        #   2) 该目录存在就直接 local_files_only 加载，完全不需要网络
        #   3) 都没命中时按模型名加载（会走 HF_ENDPOINT，默认已设为 hf-mirror 镜像）
        sources: List[Tuple[str, bool]] = []
        if self.local_dir and looks_like_model_dir(self.local_dir):
            sources.append((self.local_dir, True))
        guessed = model_local_dir(self.model_id)
        if guessed and guessed != self.local_dir and looks_like_model_dir(guessed):
            sources.append((guessed, True))
        if not sources:
            sources.append((self.model_id, self.local_files_only))

        last_exc = ""
        for source, offline in sources:
            try:
                kwargs: Dict[str, Any] = {}
                if offline:
                    kwargs["local_files_only"] = True
                self._processor = CLIPImageProcessor.from_pretrained(source, **kwargs)
                self._torch_model = CLIPVisionModelWithProjection.from_pretrained(
                    source, **kwargs
                )
                self._torch_model.eval()
                self.backend = "torch"
                self.available = True
                self._dim = 0
                return True
            except Exception as exc:  # noqa: BLE001
                last_exc = f"{source}: {type(exc).__name__}: {str(exc)[:160]}"
                continue
        target = model_local_dir(self.model_id) or self.local_dir
        self.download_hint = (
            f"可发送 selfimage download 让插件从镜像站"
            f"（默认 hf-mirror.com）下载权重到：{target}"
        )
        self.last_error = (
            f"本地图像模型不可用：{last_exc or '未找到权重'}。{self.download_hint}"
        )
        return False

    # -------- 编码 --------
    def encode(self, data: bytes, side: int = DEFAULT_IMAGE_SIDE) -> List[float]:
        """把图片字节编码成归一化向量；不可用或失败返回空列表。"""
        if not data:
            return []
        if not self.load():
            return []
        tensor = preprocess_for_clip(data, side)
        if tensor is None:
            return []
        if self.backend == "onnx":
            vec = self._encode_onnx(tensor)
        else:
            vec = self._encode_torch(data)
        out = normalize_vector(vec)
        if out and not self._dim:
            self._dim = len(out)
        return out

    def _encode_onnx(self, tensor: Any) -> Any:
        try:
            inputs = {self._input_name: tensor}
            outputs = self._session.run(None, inputs)  # type: ignore[union-attr]
            for out in outputs:
                arr = getattr(out, "shape", None)
                if arr is not None and len(arr) == 2:
                    return out
            return outputs[0] if outputs else []
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"ONNX 推理失败：{exc}"
            return []

    def _encode_torch(self, data: bytes) -> Any:
        try:
            import torch  # type: ignore
            from PIL import Image

            with Image.open(io.BytesIO(data)) as img:
                image = img.convert("RGB")
            inputs = self._processor(images=image, return_tensors="pt")  # type: ignore[misc]
            with torch.no_grad():
                out = self._torch_model(**inputs)  # type: ignore[misc]
            emb = getattr(out, "image_embeds", None)
            if emb is None:
                emb = out[0] if isinstance(out, (tuple, list)) else out
            return emb[0].tolist()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"PyTorch 推理失败：{exc}"
            return []


# ---------------------------------------------------------------------------
# 自我形象记忆：目录扫描 + 索引缓存 + 判别
# ---------------------------------------------------------------------------
class SelfImageMemory:
    """
    用法：
        mem = SelfImageMemory(data_dir, refs_dir, model_id=..., threshold=...)
        mem.load_index()                       # 载入已有索引（不编码）
        await mem.ensure_index(force=True)     # 建/重建索引（编码预设图，只做一次）
        verdict = await mem.classify(image_bytes)   # ('self'|'maybe'|'not_self', score, ref)
    所有方法的失败都降级为"未判定"，不会抛给聊天链路。
    """

    def __init__(
        self,
        data_dir: str,
        refs_dir: str,
        model_id: str = DEFAULT_MODEL_ID,
        confident: float = DEFAULT_CONFIDENT_THRESHOLD,
        borderline: float = DEFAULT_BORDERLINE_THRESHOLD,
        local_files_only: bool = False,
        image_side: int = DEFAULT_IMAGE_SIDE,
        local_dir: str = "",
        mirror_url: str = "",
    ) -> None:
        self.data_dir = str(data_dir or "")
        self.refs_dir = str(refs_dir or "")
        self.model_id = str(model_id or DEFAULT_MODEL_ID)
        self.confident = float(confident)
        self.borderline = float(borderline)
        # 判别/索引失败的原因（给日志用）：以前失败是静默的，查不出"这张图为什么没被判别"
        self.last_error = ""
        self.image_side = int(image_side)
        self.local_dir = str(local_dir or model_local_dir(self.model_id))
        self.mirror_url = str(mirror_url or "")
        self.encoder = ClipEncoder(
            self.model_id,
            local_files_only=local_files_only,
            local_dir=self.local_dir,
            mirror_url=self.mirror_url,
        )
        self.samples: List[Tuple[str, List[float]]] = []
        self.hashes: Dict[str, List[float]] = {}     # 图片内容哈希 -> 向量（L0 缓存）
        self.meta: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def download_weights(self) -> Tuple[bool, str]:
        """把模型权重从镜像站下载到本地目录（同步；请在 executor 里调用）。"""
        return download_model_from_mirror(
            self.model_id, self.local_dir, self.mirror_url
        )

    # -------- 路径 --------
    @property
    def index_path(self) -> str:
        return os.path.join(self.data_dir, "self_image_index.json")

    def cache_path(self) -> str:
        return os.path.join(self.data_dir, "self_image_cache.json")

    # -------- 索引 --------
    def load_index(self) -> bool:
        """载入磁盘上的索引（参考向量 + 哈希缓存）。"""
        ok = False
        try:
            if os.path.isfile(self.index_path):
                with open(self.index_path, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                if isinstance(data, dict):
                    version = int(data.get("version") or 0)
                    refs = data.get("refs") or []
                    self.meta = {
                        "version": version,
                        "model": data.get("model") or "",
                        "backend": data.get("backend") or "",
                        "built_at": data.get("built_at") or 0,
                        "refs": [r.get("name") for r in refs if isinstance(r, dict)],
                    }
                    samples: List[Tuple[str, List[float]]] = []
                    for item in refs:
                        if not isinstance(item, dict):
                            continue
                        vec = item.get("vector") or []
                        name = str(item.get("name") or "")
                        if name and vec:
                            samples.append((name, [float(x) for x in vec]))
                    self.samples = samples
                    ok = bool(samples)
        except Exception:  # noqa: BLE001
            self.samples = []
            self.meta = {}
            ok = False
        try:
            if os.path.isfile(self.cache_path()):
                with open(self.cache_path(), "r", encoding="utf-8") as fp:
                    cache = json.load(fp)
                if isinstance(cache, dict):
                    self.hashes = {
                        str(k): [float(x) for x in v]
                        for k, v in cache.items()
                        if isinstance(v, list) and v
                    }
        except Exception:  # noqa: BLE001
            self.hashes = {}
        return ok

    def ref_images(self) -> List[str]:
        """列出预设形象图（按文件名排序）。"""
        out: List[str] = []
        try:
            if not os.path.isdir(self.refs_dir):
                return out
            for name in sorted(os.listdir(self.refs_dir)):
                path = os.path.join(self.refs_dir, name)
                if os.path.isfile(path) and is_supported_image(name):
                    out.append(path)
        except Exception:  # noqa: BLE001
            return []
        return out

    def save_index(self) -> bool:
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            payload = {
                "version": EMBED_CACHE_VERSION,
                "model": self.model_id,
                "backend": self.encoder.backend,
                "built_at": time.time(),
                "refs": [{"name": n, "vector": v} for n, v in self.samples],
            }
            tmp = self.index_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, ensure_ascii=False)
            os.replace(tmp, self.index_path)
            with open(self.cache_path(), "w", encoding="utf-8") as fp:
                json.dump(self.hashes, fp, ensure_ascii=False)
            self.meta = {
                "version": EMBED_CACHE_VERSION,
                "model": self.model_id,
                "backend": self.encoder.backend,
                "built_at": payload["built_at"],
                "refs": [n for n, _ in self.samples],
            }
            return True
        except Exception:  # noqa: BLE001
            return False

    async def ensure_index(self, force: bool = False) -> Tuple[bool, str]:
        """
        确保索引可用（**只在首次/图库变动时**做编码，聊天期间永远不重复做）：
        返回 (是否可用, 说明文本)。
        """
        import asyncio

        def _build() -> Tuple[bool, str]:
            with self._lock:
                if not force and self.samples:
                    return True, f"索引已就绪：{describe_index(self.meta)}"
                paths = self.ref_images()
                if not paths:
                    return False, f"预设形象图目录为空：{self.refs_dir}"
                if not self.encoder.load():
                    return False, self.encoder.last_error or "本地图像模型不可用"
                samples: List[Tuple[str, List[float]]] = []
                skipped = 0
                for path in paths:
                    try:
                        with open(path, "rb") as fp:
                            data = fp.read()
                    except Exception:  # noqa: BLE001
                        skipped += 1
                        continue
                    vec = self.encoder.encode(data, self.image_side)
                    if vec:
                        samples.append((os.path.basename(path), vec))
                    else:
                        skipped += 1
                if not samples:
                    return False, "预设形象图全部编码失败（检查图片格式/模型是否匹配）"
                self.samples = samples
                self.save_index()
                # 注意：meta 由 save_index 写入，故这里要在保存之后再取描述
                msg = f"已建立索引：{describe_index(self.meta)}"
                if skipped:
                    msg += f"（{skipped} 张跳过）"
                return True, msg

        try:
            return await asyncio.get_running_loop().run_in_executor(None, _build)
        except RuntimeError:
            return _build()
        except Exception as exc:  # noqa: BLE001
            return False, f"建立索引失败：{exc}"

    # -------- 判别 --------
    async def classify(self, data: bytes) -> Tuple[str, float, str]:
        """
        判别一张图：返回 (verdict, score, ref_name)。
        L0 命中缓存直接返回；否则本地编码一次并写缓存。
        """
        import asyncio

        if not data:
            return "unknown", 0.0, ""
        key = sha1_hex(data)
        cached = self.hashes.get(key)
        if cached:
            name, score = best_match(cached, self.samples)
            return classify_similarity(score, self.confident, self.borderline), score, name
        if not self.samples:
            self.last_error = "索引里没有任何参考图（先跑 selfimage rebuild）"
            return "unknown", 0.0, ""

        def _work() -> Tuple[str, float, str]:
            vec = self.encoder.encode(data, self.image_side)
            if not vec:
                # 编码失败（动图/损坏/格式不支持）时会走到这里。以前是静默返回 unknown，
                # 于是"这张图为什么没被判别"完全查不出来；现在留一条线索。
                self.last_error = (
                    f"编码失败：{len(data)} 字节，可能是动图、损坏文件或不支持的格式"
                )
                return "unknown", 0.0, ""
            name, score = best_match(vec, self.samples)
            with self._lock:
                self.hashes[key] = vec
                if len(self.hashes) > 2000:      # 简单上限，防止无限增长
                    for old in list(self.hashes.keys())[:500]:
                        self.hashes.pop(old, None)
            return classify_similarity(score, self.confident, self.borderline), score, name

        try:
            verdict, score, name = await asyncio.get_running_loop().run_in_executor(None, _work)
        except RuntimeError:
            verdict, score, name = _work()
        except Exception:  # noqa: BLE001
            return "unknown", 0.0, ""
        if verdict != "unknown" and key in self.hashes:
            # 批量落盘：只在缓存变大时偶尔写，避免每张图都写文件
            if len(self.hashes) % 20 == 0:
                self.save_index()
        return verdict, score, name


def looks_like_self_question(text: str) -> bool:
    """用户是不是在问"这是你吗"（纯函数，便于测试）——用于调整注入语气。"""
    raw = str(text or "")
    if not raw:
        return False
    pattern = (
        r"这是你|是你吗|是你么|是你吧|像你|好像你|你的图|你的照片"
        r"|你本人|你长这样|认得出来吗|认得出吗"
    )
    return bool(re.search(pattern, raw))
