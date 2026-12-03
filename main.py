# -*- coding: utf-8 -*-
"""astrbot_plugin_self_image 自我形象判别插件。

功能：
- 本地 CLIP（Chinese-CLIP）判别用户发来的图片是不是机器人自己，0 token 消耗；
- 判别结论按配置作为临时内容块注入 LLM 请求，默认只写日志、不注入；
- selfimage 指令查看图库与模型状态，rebuild 重建索引，download 走镜像下载权重；
- 权重与图库默认存放在用户主目录下的独立资产目录，插件更新不会删除。

image_memory.py 随本插件分发；缺少 torch、transformers、onnxruntime 或 PIL 时
该功能静默不可用，不影响聊天。core_auth 为软依赖，缺失时管理指令仅内置超管可用。
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import sys as _sys
import time
from typing import Any, Callable, Dict, List, Optional, Set

from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent, MessageChain
from astrbot.api.star import Context, Star

PLUGIN_NAME = "astrbot_plugin_self_image"

# 内置超级管理员，默认留空，权限走 AstrBot 后台管理员配置
BUILTIN_SUPER_ADMINS: set = set()

# 角色等级（与权限核心一致）
ROLE_NORMAL = 0
ROLE_ADMIN = 1
ROLE_SUPER = 2

# ---------------------------------------------------------------------------
# 自我形象记忆模块（image_memory.py，可选）：
# 手动加载并注册进 sys.modules，避免依赖 AstrBot 的插件目录导入行为；
# 任何失败都只是"该功能不可用"，不影响插件其它部分。
# ---------------------------------------------------------------------------
SELF_IMAGE_MODULE_NAME = "astrbot_plugin_self_image_memory"


def _load_self_image_module():
    """加载 image_memory.py（可选模块），走标准 importlib 机制。

    从插件自身目录按文件路径生成模块并注册进 sys.modules，失败只当该功能不可用。
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_memory.py")
    if not os.path.isfile(path):
        return None
    try:
        spec = importlib.util.spec_from_file_location(SELF_IMAGE_MODULE_NAME, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        _sys.modules[SELF_IMAGE_MODULE_NAME] = module
        spec.loader.exec_module(module)
        return module
    except Exception as exc:  # noqa: BLE001
        _sys.modules.pop(SELF_IMAGE_MODULE_NAME, None)
        logger.warning(f"[{PLUGIN_NAME}] image_memory.py 加载失败（该功能不可用）：{exc}")
        return None


self_image_module = _load_self_image_module()

# 自检：模块太旧（缺新函数）时直接当作不可用，避免运行期才炸 AttributeError
SELF_IMAGE_REQUIRED_API = (
    "SelfImageMemory",
    "looks_like_model_dir",
    "image_bytes_from_any",
    "render_self_image_note",
    "classify_similarity",
)
if self_image_module is not None:
    _missing = [n for n in SELF_IMAGE_REQUIRED_API if not hasattr(self_image_module, n)]
    if _missing:
        logger.warning(
            f"[{PLUGIN_NAME}] image_memory.py 版本过旧，缺少 {_missing}；"
            f"自我形象判别已停用（请重新上传插件文件并重载插件）"
        )
        self_image_module = None

# 与权限核心共用的事件标记键
_CMD_MARKED_EXTRA_KEY = "core_auth_cmd_handled"

DEFAULT_SELF_IMAGE_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"

DEFAULT_SELF_IMAGE_CONFIDENT = 0.90

DEFAULT_SELF_IMAGE_BORDERLINE = 0.86

# 机器人名字关键词，默认留空，由用户在配置页填写
DEFAULT_INSULT_TARGET_NAMES: List[str] = []

def _norm_qq(value: Any) -> str:
    """把任意形态的 QQ 号归一化为纯数字字符串。"""
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text

def _uid_of(event: AstrMessageEvent) -> str:
    """提取消息发送者 id，只使用官方可靠来源：get_sender_id 与消息对象的 sender。

    无法确定时返回空字符串，绝不从 session_id 尾部猜测（群聊里那是群号）。
    """
    # 1) 官方接口
    try:
        getter = getattr(event, "get_sender_id", None)
        if callable(getter):
            uid = getter()
            if uid not in (None, ""):
                return _norm_qq(uid)
    except Exception:
        pass

    # 2) 官方消息对象 sender
    try:
        sender = getattr(getattr(event, "message_obj", None), "sender", None)
        if sender is not None:
            if isinstance(sender, dict):
                for key in ("user_id", "qq", "userId", "uid"):
                    text = _norm_qq(sender.get(key, ""))
                    if text:
                        return text
            else:
                for attr in ("user_id", "qq", "userId", "uid"):
                    try:
                        text = _norm_qq(getattr(sender, attr, ""))
                        if text:
                            return text
                    except Exception:
                        continue
    except Exception:
        pass

    # 3) 明确的空值：宁可不判定，也不要用群号/会话号冒充发送者
    return ""

def _self_id_of(event: AstrMessageEvent) -> str:
    """提取机器人自身 id（官方接口优先）。"""
    try:
        getter = getattr(event, "get_self_id", None)
        if callable(getter):
            value = getter()
            if value not in (None, ""):
                return _norm_qq(value)
    except Exception:
        pass
    try:
        return _norm_qq(getattr(getattr(event, "message_obj", None), "self_id", ""))
    except Exception:
        return ""

def _group_id_of(event: AstrMessageEvent) -> str:
    """提取群号（私聊为空）——仅用于日志/区分场景，绝不作为发送者身份。"""
    try:
        getter = getattr(event, "get_group_id", None)
        if callable(getter):
            value = getter()
            if value not in (None, ""):
                return _norm_qq(value)
    except Exception:
        pass
    try:
        return _norm_qq(getattr(getattr(event, "message_obj", None), "group_id", ""))
    except Exception:
        return ""


class SelfImagePlugin(Star):
    """自我形象判别（本地 CLIP，这图是不是我自己）。"""

    def __init__(self, context: Context, config: Any = None) -> None:
        super().__init__(context)
        self.config = config
        # 自我形象记忆：懒加载 + 索引缓存
        self._self_image_memory: Any = None
        self._self_image_key: str = ""
        global _ACTIVE_PLUGIN
        _ACTIVE_PLUGIN = self
        logger.info(f"[{PLUGIN_NAME}] 自我形象判别插件已加载。")

    # ---------------- 配置读取 ----------------
    def _conf(self, key: str, default: Any) -> Any:
        cfg = self.config
        if cfg is None:
            return default
        for getter in (lambda: cfg.get(key), lambda: cfg[key], lambda: getattr(cfg, key)):
            try:
                value = getter()
                if value is not None:
                    return value
            except Exception:  # noqa: BLE001
                continue
        return default

    # ---------------- 数据存储路径 ----------------
    def _resolve_store_dir(self) -> str:
        """持久化目录：统一落到 data/plugin_data/<plugin_name>/。

        优先用官方路径助手 get_astrbot_plugin_data_path()；拿不到时回退到
        上下文暴露的 data 目录，再回退到 ASTRBOT_ROOT / ~/.astrbot。
        不写插件自身目录，也不写 data/plugins。
        """
        try:
            from astrbot.core.utils.astrbot_path import (  # type: ignore
                get_astrbot_plugin_data_path,
            )

            root = get_astrbot_plugin_data_path()
            if root:
                return os.path.join(str(root), PLUGIN_NAME)
        except Exception:  # noqa: BLE001
            pass
        base = None
        for attr in ("data_dir", "base_dir"):
            try:
                value = getattr(self.context, attr, None)
            except Exception:  # noqa: BLE001
                value = None
            if value:
                base = str(value)
                break
        if base:
            normalized = os.path.normpath(base)
            if os.path.basename(normalized) == "data":
                return os.path.join(normalized, "plugin_data", PLUGIN_NAME)
            return os.path.join(normalized, "data", "plugin_data", PLUGIN_NAME)
        astrbot_root = os.environ.get("ASTRBOT_ROOT") or os.path.join(
            os.path.expanduser("~"), ".astrbot"
        )
        return os.path.join(astrbot_root, "data", "plugin_data", PLUGIN_NAME)

    def _resolve_store_path(self) -> Optional[str]:
        return os.path.join(self._resolve_store_dir(), "self_image.json")

    # ---------------- 临时内容块 ----------------
    def _make_text_part(self, text: str):
        """构造注入用的内容块：优先用官方 TextPart，失败则退化为 dict。"""
        part = None
        try:
            from astrbot.core.agent.message import TextPart  # type: ignore

            part = TextPart(text=text)
        except Exception:  # noqa: BLE001
            part = {"type": "text", "text": text}
        if bool(self._conf("wake_context_mark_temp", True)):
            try:
                marker = getattr(part, "mark_as_temp", None) or getattr(
                    part, "make_as_temp", None
                )
                if callable(marker):
                    marked = marker()
                    if marked is not None:
                        part = marked
            except Exception:  # noqa: BLE001
                pass
        return part

    # ---------------- 跨插件适配（权限核心） ----------------
    def _get_core(self):
        """运行时获取权限核心插件实例（懒加载，避免插件加载顺序问题）。"""
        # 优先走 AstrBot 官方插件注册中心
        try:
            _getter = getattr(self.context, "get_registered_star", None)
            if callable(_getter):
                _md = _getter("astrbot_plugin_core_auth")
                if _md is not None:
                    _inst = getattr(_md, "star_cls", None)
                    if _inst is not None:
                        return _inst
        except Exception:  # noqa: BLE001
            pass
        try:
            from astrbot_plugin_core_auth.main import get_core_plugin as _core_hook  # type: ignore

            return _core_hook()
        except Exception:  # noqa: BLE001
            return None

    def _learn_self_safe(self, event: AstrMessageEvent) -> None:
        """记录机器人自身 id（转发给权限核心，它含防误判保护）。"""
        core = self._get_core()
        if core is not None:
            try:
                core._learn_self(event)
            except Exception:  # noqa: BLE001
                pass

    def _audit_action_safe(
        self, event_kind: str, actor: str, target: str = "", detail: str = "", ok: bool = True
    ) -> None:
        """管理员动作审计转发给权限核心；核心缺失时静默跳过。"""
        core = self._get_core()
        if core is not None:
            try:
                core._audit_action(event_kind, actor, target, detail, ok=ok)
            except Exception:  # noqa: BLE001
                pass

    def _admin_ok(self, event: AstrMessageEvent) -> bool:
        """管理指令门禁：插件角色（管理员及以上）或后台管理员均可。"""
        core = self._get_core()
        if core is not None:
            try:
                return int(core._effective_role(event)) >= ROLE_ADMIN
            except Exception:  # noqa: BLE001
                pass
        uid = _uid_of(event)
        return bool(uid) and uid in BUILTIN_SUPER_ADMINS

    @staticmethod
    def _is_at_self(event: AstrMessageEvent, self_id: str) -> bool:
        """消息链里是否 @ 了机器人自己。"""
        if not self_id:
            return False
        try:
            chain = getattr(getattr(event, "message_obj", None), "message", None) or []
            for comp in chain:
                qq = getattr(comp, "qq", None)
                if qq is None:
                    continue
                if _norm_qq(qq) == self_id:
                    return True
                # AtAll / 全体成员
                if str(qq).lower() in ("all", "-1"):
                    return True
        except Exception:  # noqa: BLE001
            pass
        return False

    # ---------------- 指令标记（与权限核心共用同一个 event extra） ----------------
    def _mark_cmd(self, event: AstrMessageEvent) -> None:
        try:
            setter = getattr(event, "set_extra", None)
            if callable(setter):
                setter(_CMD_MARKED_EXTRA_KEY, True)
        except Exception:  # noqa: BLE001
            pass

    def _is_cmd_marked(self, event: AstrMessageEvent) -> bool:
        try:
            getter = getattr(event, "get_extra", None)
            if callable(getter):
                return bool(getter(_CMD_MARKED_EXTRA_KEY, False))
        except Exception:  # noqa: BLE001
            pass
        return False

    # 使用独立顶层指令，不注册 admin 指令组，避免与其他插件的同名指令组互相掐断。
    # 同时保留纯文本兜底，让老的「admin selfimage」写法仍然可用。
    @filter.command("selfimage", alias={"形象", "认脸"})
    async def cmd_selfimage(self, event: AstrMessageEvent, arg: str = ""):
        """
        查看/重建"自我形象"索引（管理员及以上）。
        用法：/selfimage [rebuild|download]（也兼容 admin selfimage 写法）
        """
        self._mark_cmd(event)
        if not self._admin_ok(event):
            yield event.plain_result("权限不足：仅管理员可管理自我形象索引。")
            event.stop_event()
            return
        yield event.plain_result(await self._admin_rebuild_self_image(arg, _uid_of(event)))

    async def _admin_rebuild_self_image(self, arg: str = "", actor: str = "") -> str:
        """
        selfimage 指令：显示图库目录与状态；带 rebuild 时重建索引。
        输出里带**完整绝对路径**，避免用户在隐藏目录里找不到放图的位置。
        """
        refs_dir = self._self_refs_dir()
        count = self._count_ref_images(refs_dir)
        action = str(arg or "").strip().lower()
        force = action in ("rebuild", "重建", "刷新", "reload")
        want_download = action in ("download", "下载", "get", "fetch")
        lines: List[str] = []

        if not bool(self._self_image_conf("self_image_enabled")):
            return "自我形象判别已被配置关闭（self_image_enabled=false）。"

        if self_image_module is None:
            return (
                "自我形象判别不可用：image_memory.py 没有随插件一起上传。\n"
                f"放图目录：{refs_dir}"
            )

        local_dir = self._self_image_local_dir()
        model_id = str(self._self_image_conf("self_image_model_id") or "")
        mirror = str(self._self_image_conf("self_image_mirror_url") or "")
        # 只读一下已有的索引元信息（纯文件读取，**不加载模型**）
        mem_meta: Dict[str, Any] = {}
        try:
            index_path = os.path.join(self._self_image_data_dir(), "self_image_index.json")
            if os.path.isfile(index_path):
                with open(index_path, "r", encoding="utf-8") as fp:
                    loaded = json.load(fp)
                if isinstance(loaded, dict):
                    mem_meta = loaded
        except Exception:  # noqa: BLE001
            mem_meta = {}
        # 旧位置的权重兼容：外部目录没有、但插件目录里下过 -> 搬过来
        if not self_image_module.looks_like_model_dir(local_dir):
            old_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "data", "models",
                model_id.replace("\\", "/").split("/")[-1] or "model",
            )
            if self_image_module.looks_like_model_dir(old_dir):
                try:
                    import shutil as _shutil

                    os.makedirs(os.path.dirname(local_dir), exist_ok=True)
                    _shutil.copytree(old_dir, local_dir, dirs_exist_ok=True)
                    logger.info(f"[{PLUGIN_NAME}] 已把模型权重搬到独立目录：{local_dir}")
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[{PLUGIN_NAME}] 模型权重迁移失败：{exc}")

        if want_download:
            mem = self._ensure_self_image_memory()
            if mem is None:
                return "自我形象记忆初始化失败，见 AstrBot 日志。"
            lines.append("【下载本地图像模型权重】")
            lines.append(f"模型：{model_id}")
            lines.append(f"镜像：{mirror or '（未设置，直连 HuggingFace）'}")
            lines.append(f"目标目录：{local_dir}")
            lines.append("开始下载（首次约 100~700MB，可能需要几分钟）…")
            try:
                import asyncio as _aio

                ok, why = await _aio.get_running_loop().run_in_executor(
                    None, mem.download_weights
                )
            except Exception as exc:  # noqa: BLE001
                ok, why = False, f"下载异常：{exc}"
            lines.append(f"结果：{'成功' if ok else '失败'} — {why}")
            if ok:
                lines.append("接下来发：selfimage rebuild")
            else:
                lines.append(
                    "若镜像也不通：可在能联网的机器上下载该模型，"
                    f"整个目录拷到 {local_dir}"
                )
            self._audit_action_safe("selfimage", actor, local_dir, f"download ok={ok}", ok=ok)
            return "\n".join(lines)

        lines.append("【自我形象判别】")
        lines.append(f"放图目录（完整路径）：{refs_dir}")
        lines.append(f"当前图片数量：{count} 张")
        lines.append(f"模型权重目录：{local_dir}")
        lines.append(f"权重是否就位：{'是' if self_image_module.looks_like_model_dir(local_dir) else '否'}")

        if count <= 0:
            lines.append("")
            lines.append("下一步（三步）：")
            lines.append(f"1) 打开这个文件夹：{refs_dir}")
            lines.append("   （Windows 里 .astrbot 是隐藏文件夹，找不到就按 Win+R 粘贴上面的完整路径回车）")
            lines.append("2) 把「就是它自己」的图拖进去，5~30 张，png/jpg/webp 都行")
            lines.append("3) 回来发：selfimage rebuild")
            self._audit_action_safe("selfimage", actor, refs_dir, "图库为空", ok=False)
            return "\n".join(lines)

        if not force:
            # 状态查询**不加载模型**（加载一次要 30 秒、占约 700MB 内存），
            # 只看文件在不在、索引建没建 —— 避免"查个状态把机器人卡住"
            weights_ok = bool(self_image_module.looks_like_model_dir(local_dir))
            index_ok = bool(self_image_module.looks_like_model_dir(local_dir)) and bool(mem_meta)
            lines.append(f"模型权重：{'已就位' if weights_ok else '未就位（发 selfimage download）'}")
            lines.append(f"索引状态：{'已建立（' + str(len(mem_meta.get('refs') or [])) + ' 张）' if index_ok else '未建立'}")
            lines.append("")
            lines.append("要重新编码这些图，发：selfimage rebuild")
            self._audit_action_safe("selfimage", actor, refs_dir, f"{count} 张，状态查询", ok=True)
            return "\n".join(lines)

        mem = self._ensure_self_image_memory()
        if mem is None:
            lines.append("模型状态：不可用（检查 image_memory.py、依赖与模型权重）")
            self._audit_action_safe("selfimage", actor, refs_dir, "模块不可用", ok=False)
            return "\n".join(lines)
        ready, why = await mem.ensure_index(force=True)
        lines.append("")
        lines.append(f"重建结果：{'成功' if ready else '失败'} — {why}")
        if not ready:
            lines.append(
                "常见原因：① 权重没下载（发 selfimage download 走镜像下载）；"
                "② 图片格式不支持；③ 依赖缺失（onnxruntime / transformers / torch / PIL）。"
            )
        self._audit_action_safe("selfimage", actor, refs_dir, why, ok=ready)
        return "\n".join(lines)

    def _self_image_conf(self, key: str):
        defaults = {
            "self_image_enabled": True,
            "self_image_mode": "addressed",   # addressed=只在被叫到时判 / all=所有图片都判
            "self_image_refs_dir": "self_refs",
            "self_image_data_root": "",   # 留空= data/plugin_data/<plugin>/；可填相对子目录名
            "self_image_model_id": DEFAULT_SELF_IMAGE_MODEL,
            "self_image_confident_threshold": DEFAULT_SELF_IMAGE_CONFIDENT,
            "self_image_borderline_threshold": DEFAULT_SELF_IMAGE_BORDERLINE,
            "self_image_max_per_message": 2,     # 一条消息最多判几张图（防多图刷屏）
            "self_image_inject_not_self": True,
            "self_image_inject_note": False,   # 判别结果是否进上下文，默认只写日志
            "self_image_local_files_only": False,  # 只允许用本地权重，不联网下载
            "self_image_mirror_url": "https://hf-mirror.com",  # 权重下载镜像，留空直连
            "self_image_debug_log": True,
        }
        return self._conf(key, defaults[key])

    def _self_refs_candidates(self) -> List[str]:
        """预设形象图目录的候选位置，按优先级返回：

        1. 配置里的绝对路径；
        2. 独立资产根目录；
        3. 插件目录及其 data 子目录（兼容旧位置）。

        第一个已存在且有图的胜出，否则返回可创建的候选列表。
        """
        raw = str(self._self_image_conf("self_image_refs_dir") or "self_refs").strip() or "self_refs"
        if os.path.isabs(raw):
            return [raw]
        # 默认放到独立目录（插件更新不会删）；插件目录只作为旧位置的兼容候选
        storage_root = self._self_storage_root()
        plugin_dir = os.path.dirname(os.path.abspath(__file__))
        bases = [storage_root, plugin_dir]
        store_dir = os.path.dirname(self._resolve_store_path() or "")
        if store_dir and store_dir not in bases:
            bases.append(store_dir)
        out: List[str] = []
        for base in bases:
            candidate = os.path.join(base, raw)
            if candidate not in out:
                out.append(candidate)
            nested = os.path.join(base, "data", raw)
            if nested not in out:
                out.append(nested)
        return out

    def _count_ref_images(self, path: str) -> int:
        try:
            if not os.path.isdir(path):
                return 0
            exts = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
            return sum(
                1
                for name in os.listdir(path)
                if name.lower().endswith(exts) and os.path.isfile(os.path.join(path, name))
            )
        except Exception:  # noqa: BLE001
            return 0

    def _readme_for_refs_dir(self) -> str:
        return (
            "把「就是机器人自己」的图片放进这个文件夹，然后在 QQ 里发指令：\n"
            "    selfimage rebuild\n"
            "\n"
            "放什么：\n"
            "  - 5~30 张最佳；不同角度、不同表情、不同画风各来几张，别只放一张；\n"
            "  - 越接近群里会出现的图（头像、立绘、表情包、同人图）越准；\n"
            "  - 支持 png / jpg / jpeg / webp / gif / bmp。\n"
            "\n"
            "放完/换图之后都要重新执行一次 selfimage rebuild。\n"
            "这个文件（_PUT_IMAGES_HERE.txt）可以留着，不影响判别。\n"
        )

    def _migrate_legacy_assets(self, target: str) -> None:
        """把旧版放在用户主目录的资产目录一次性迁移到 plugin_data 下。"""
        if getattr(self, "_legacy_assets_migrated", False):
            return
        self._legacy_assets_migrated = True
        legacy = os.path.join(os.path.expanduser("~"), ".astrbot_core_auth_assets")
        if not os.path.isdir(legacy):
            return
        if os.path.isdir(target) and os.listdir(target):
            return
        try:
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.path.isdir(target):
                os.rmdir(target)
            shutil.move(legacy, target)
            logger.info(f"[{PLUGIN_NAME}] 旧资产目录已迁移：{legacy} -> {target}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"[{PLUGIN_NAME}] 旧资产目录迁移失败，继续使用新目录：{exc}"
            )

    def _self_storage_root(self) -> str:
        """资产存放根目录（权重、图库、索引）。

        默认落在 data/plugin_data/astrbot_plugin_self_image/，与插件代码解耦，
        更新或重装插件不会丢失。self_image_data_root 只接受该目录下的相对子目录名，
        填绝对路径或带 .. 的值会被忽略，避免持久化数据散落到任意位置。
        """
        default_root = self._resolve_store_dir()
        raw = str(self._self_image_conf("self_image_data_root") or "").strip()
        target = default_root
        if raw:
            rel = raw.replace("\\", "/").strip("/")
            if os.path.isabs(raw) or ".." in rel.split("/"):
                logger.warning(
                    f"[{PLUGIN_NAME}] self_image_data_root 只接受相对子目录名，"
                    f"已忽略 {raw!r}，改用默认目录 {default_root}"
                )
            else:
                target = os.path.join(default_root, rel)
        self._migrate_legacy_assets(default_root)
        try:
            os.makedirs(target, exist_ok=True)
        except Exception:  # noqa: BLE001
            pass
        return target

    def _self_refs_dir(self) -> str:
        """
        解析预设形象图目录，并**保证它存在**（顺手写一个说明文件，方便用户找到）。
        返回最终使用的绝对路径。
        """
        candidates = self._self_refs_candidates()
        chosen = ""
        for path in candidates:
            if self._count_ref_images(path) > 0:
                chosen = path
                break
        if not chosen:
            for path in candidates:
                if os.path.isdir(path):
                    chosen = path
                    break
        if not chosen:
            chosen = candidates[0] if candidates else os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "self_refs"
            )
        # 旧位置兼容：插件目录里有图而资产目录为空时自动搬过来。
        if not self._count_ref_images(chosen):
            for path in candidates:
                if path == chosen or self._count_ref_images(path) <= 0:
                    continue
                try:
                    import shutil as _shutil

                    os.makedirs(chosen, exist_ok=True)
                    moved = 0
                    for name in os.listdir(path):
                        src = os.path.join(path, name)
                        if not os.path.isfile(src):
                            continue
                        if not name.lower().endswith(
                            (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
                        ):
                            continue
                        dst = os.path.join(chosen, name)
                        if not os.path.exists(dst):
                            _shutil.copy2(src, dst)
                            moved += 1
                    if moved:
                        logger.info(
                            f"[{PLUGIN_NAME}] 已把 {moved} 张预设形象图搬到独立目录：{chosen}"
                        )
                        break
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[{PLUGIN_NAME}] 预设形象图迁移失败：{exc}")
        # 保证目录存在，并放一个"把图放这里"的说明（失败也无所谓）
        try:
            os.makedirs(chosen, exist_ok=True)
            note = os.path.join(chosen, "_PUT_IMAGES_HERE.txt")
            if not os.path.exists(note):
                with open(note, "w", encoding="utf-8") as fp:
                    fp.write(self._readme_for_refs_dir())
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[{PLUGIN_NAME}] 预设形象图目录准备失败：{exc}")
        return chosen

    def _self_image_data_dir(self) -> str:
        """索引与哈希缓存的存放目录，与权重、图库同根，避免更新插件时被覆盖。"""
        root = self._self_storage_root()
        try:
            os.makedirs(root, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[{PLUGIN_NAME}] 自我形象数据目录创建失败：{exc}")
        return root

    def _self_image_models_dir(self) -> str:
        """模型权重目录（绝对路径）：<插件目录>/data/models。"""
        return os.path.join(self._self_image_data_dir(), "models")

    def _self_image_local_dir(self) -> str:
        """当前模型在本地的权重目录（绝对路径）。"""
        model_id = str(self._self_image_conf("self_image_model_id") or "").strip()
        tail = model_id.replace("\\", "/").split("/")[-1] or "model"
        return os.path.join(self._self_image_models_dir(), tail)

    def _ensure_self_image_memory(self):
        """懒加载自我形象记忆（配置或图库改了会重建实例）。"""
        if not bool(self._self_image_conf("self_image_enabled")):
            return None
        try:
            refs_dir = self._self_refs_dir()
            model_id = str(self._self_image_conf("self_image_model_id") or "")
            key = f"{refs_dir}|{model_id}"
            if self._self_image_memory is not None and self._self_image_key == key:
                return self._self_image_memory
            if self_image_module is None:
                if bool(self._self_image_conf("self_image_debug_log")):
                    logger.info(
                        f"[{PLUGIN_NAME}] 自我形象记忆模块未加载（image_memory.py 缺失或依赖不全）"
                    )
                return None
            mem = self_image_module.SelfImageMemory(
                data_dir=self._self_image_data_dir(),
                refs_dir=refs_dir,
                model_id=model_id,
                confident=float(self._self_image_conf("self_image_confident_threshold")),
                borderline=float(self._self_image_conf("self_image_borderline_threshold")),
                local_files_only=bool(self._self_image_conf("self_image_local_files_only")),
                local_dir=self._self_image_local_dir(),
                mirror_url=str(self._self_image_conf("self_image_mirror_url") or ""),
            )
            mem.load_index()
            self._self_image_memory = mem
            self._self_image_key = key
            return mem
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[{PLUGIN_NAME}] 自我形象记忆初始化失败（已跳过该功能）：{exc}")
            self._self_image_memory = None
            return None

    def _is_addressed_to_bot(self, event: AstrMessageEvent) -> bool:
        """
        这条消息是不是"在叫机器人"：@ 了它 / 提到它的名字 / 用唤醒前缀开头 / 引用了它。
        只在被叫到时才做图片判别，既省算力也避免它对着群友的图乱插话。
        """
        try:
            self._learn_self_safe(event)
            self_id = _self_id_of(event)
            if self_id and self._is_at_self(event, self_id):
                return True
            text = str(getattr(event, "message_str", "") or "")
            names = list(self._conf("insult_target_names", list(DEFAULT_INSULT_TARGET_NAMES)) or []) or list(
                DEFAULT_INSULT_TARGET_NAMES
            )
            for name in names:
                nm = str(name or "").strip()
                if nm and nm in text:
                    return True
            if text.lstrip().startswith(("/", "／", "!", "！")):
                return True
            # 引用的是机器人自己发的消息 -> 也算在跟它说话
            chain = getattr(getattr(event, "message_obj", None), "message", None) or []
            for comp in chain:
                if comp.__class__.__name__ != "Reply":
                    continue
                qq = _norm_qq(getattr(comp, "qq", "") or getattr(comp, "sender_id", ""))
                if self_id and qq and qq == self_id:
                    return True
        except Exception:  # noqa: BLE001
            return False
        return False

    def _collect_image_sources(self, event: AstrMessageEvent, req: Any = None) -> List[str]:
        """
        收集本条消息里的图片（优先用请求上已解析好的 image_urls）：
        返回 data URL / 本地路径 列表，最多 self_image_max_per_message 张。
        """
        sources: List[str] = []
        try:
            limit = int(self._self_image_conf("self_image_max_per_message"))
        except (TypeError, ValueError):
            limit = 2
        limit = max(0, limit)
        if limit == 0:
            return []
        try:
            urls = getattr(req, "image_urls", None) if req is not None else None
            if isinstance(urls, (list, tuple)):
                for item in urls:
                    if isinstance(item, str) and item.strip():
                        sources.append(item.strip())
                    if len(sources) >= limit:
                        return sources
        except Exception:  # noqa: BLE001
            pass
        try:
            chain = getattr(getattr(event, "message_obj", None), "message", None) or []
            for comp in chain:
                if comp.__class__.__name__ != "Image":
                    continue
                for attr in ("url", "file", "path"):
                    value = getattr(comp, attr, None)
                    if isinstance(value, str) and value.strip():
                        sources.append(value.strip())
                        break
                if len(sources) >= limit:
                    break
        except Exception:  # noqa: BLE001
            pass
        return sources[:limit] if limit else []

    async def _classify_images(self, event: AstrMessageEvent, req: Any) -> List[str]:
        """对消息里的图片做判别，返回要注入的判定句，每条图一句。

        默认不注入判定（self_image_inject_note=false），判别结果只写日志，
        避免模型把话题引到是不是我上面。需要注入时打开对应开关。
        """
        if not bool(self._self_image_conf("self_image_enabled")):
            return []
        mode = str(self._self_image_conf("self_image_mode") or "addressed").lower()
        if mode != "all" and not self._is_addressed_to_bot(event):
            return []
        sources = self._collect_image_sources(event, req)
        if not sources:
            return []
        mem = self._ensure_self_image_memory()
        if mem is None:
            return []
        try:
            ready, why = await mem.ensure_index()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[{PLUGIN_NAME}] 自我形象索引检查失败：{exc}")
            return []
        if not ready:
            if bool(self._self_image_conf("self_image_debug_log")):
                logger.info(f"[{PLUGIN_NAME}] 自我形象判别暂不可用：{why}")
            return []
        try:
            asked = self_image_module.looks_like_self_question(
                str(getattr(event, "message_str", "") or "")
            )
        except Exception:  # noqa: BLE001
            asked = False
        inject_not_self = bool(self._self_image_conf("self_image_inject_not_self"))
        # 总开关：默认关闭，判别结果只写日志，不进上下文。
        inject_any_note = bool(self._self_image_conf("self_image_inject_note"))
        notes: List[str] = []
        for source in sources:
            try:
                data = self_image_module.image_bytes_from_any(source)
                if not data:
                    continue
                verdict, score, ref = await mem.classify(data)
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[{PLUGIN_NAME}] 图片判别失败：{exc}")
                continue
            if verdict == "unknown":
                continue
            if not inject_any_note:
                if bool(self._self_image_conf("self_image_debug_log")):
                    logger.info(
                        f"[{PLUGIN_NAME}] 图片判定：{verdict}（相似度 {score:.2f}，"
                        f"参考 {ref or '-'}）-> 按配置不注入"
                    )
                continue
            if verdict == "not_self" and not inject_not_self:
                if bool(self._self_image_conf("self_image_debug_log")):
                    logger.info(
                        f"[{PLUGIN_NAME}] 图片判定：无关图片（相似度 {score:.2f}），按配置不注入"
                    )
                continue
            note = self_image_module.render_self_image_note(
                verdict, ref, score,
                bot_name=str(self._conf("self_image_bot_name", "机器人") or "机器人"),
                asked=asked,
            )
            notes.append(note)
            if verdict == "not_self":
                logger.info(
                    f"[{PLUGIN_NAME}] 图片判定：与机器人无关（相似度 {score:.2f}）"
                )
            else:
                logger.info(
                    f"[{PLUGIN_NAME}] 图片判定：{verdict}（相似度 {score:.2f}，参考 {ref or '-'}）"
                )
        return notes

    if hasattr(filter, "on_llm_request"):

        @filter.on_llm_request()
        async def _on_llm_request_self_image(self, event: AstrMessageEvent, req):
            """本地 CLIP 判别图片是不是机器人自己，结论按配置作为临时内容块注入。

            走本地模型，不调用云端视觉 API，不增加聊天 token；任何失败静默跳过。
            """
            try:
                notes = await self._classify_images(event, req)
                if not notes:
                    return
                block = "\n".join(notes)
                parts = getattr(req, "extra_user_content_parts", None)
                if parts is None:
                    current = str(getattr(req, "system_prompt", "") or "")
                    setattr(req, "system_prompt", f"{current}\n\n{block}".strip() if current else block)
                else:
                    parts.append(self._make_text_part(block))
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[{PLUGIN_NAME}] 自我形象判别跳过：{exc}")

    # ================= 纯文本兜底：不依赖唤醒前缀也能识别"管理员 形象" =================
    @filter.event_message_type(filter.EventMessageType.ALL)
    async def _selfimage_text_fallback(self, event: AstrMessageEvent):
        """纯文本兜底：识别「管理员 形象 / admin selfimage」形式。"""
        try:
            if self._is_cmd_marked(event):
                return
            text = str(getattr(event, "message_str", "") or "").strip()
            if not text:
                return
            raw = re.sub(r"^\[?At:\d+\]?\s*", "", text)
            raw = re.sub(r"^@\S+\s*", "", raw)
            raw = raw.lstrip("/／!！.。~～ \t")
            m = re.match(
                r"^(?:admin|管理员)[\s:：,，]*(?:selfimage|形象|认脸)"
                r"(?:[\s:：,，]+(.+))?$",
                raw,
                flags=re.IGNORECASE,
            )
            if not m:
                return
            self._mark_cmd(event)
            if not self._admin_ok(event):
                yield event.plain_result("权限不足：仅管理员可管理自我形象索引。")
                event.stop_event()
                return
            arg = (m.group(1) or "").strip()
            yield event.plain_result(await self._admin_rebuild_self_image(arg, _uid_of(event)))
            event.stop_event()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[{PLUGIN_NAME}] 自我形象兜底解析跳过：{exc}")

    async def terminate(self):
        global _ACTIVE_PLUGIN
        if _ACTIVE_PLUGIN is self:
            _ACTIVE_PLUGIN = None
        logger.info(f"[{PLUGIN_NAME}] 自我形象判别插件已卸载。")


# ---------------------------------------------------------------------------
# 模块级访问点
# ---------------------------------------------------------------------------
_ACTIVE_PLUGIN: Optional["SelfImagePlugin"] = None


def get_self_image_plugin() -> Optional["SelfImagePlugin"]:
    return _ACTIVE_PLUGIN

