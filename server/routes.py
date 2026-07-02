import re
###############################################################################
#  服务器路由 — 统一异常处理的 API 路由
###############################################################################

import json
import os
import numpy as np
import asyncio
from pathlib import Path
from aiohttp import web

from utils.logger import logger
from server.chat_history import chat_history_store


# ─── 路由工具函数 ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """返回成功 JSON 响应"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """返回错误 JSON 响应"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager


AVATAR_ROOT = Path(__file__).resolve().parents[1] / "data" / "avatars"

# launch_config.json (repo root) records which model the supervisor should boot
# the server with (musetalk|wav2lip). Written by POST /server/restart, read by the
# PowerShell supervisor loop and by GET /server/info.
LAUNCH_CONFIG_PATH = Path(__file__).resolve().parents[1] / "launch_config.json"
RESTART_FLAG_PATH = Path(__file__).resolve().parents[1] / ".restart_requested"


def _read_launch_model() -> str:
    try:
        with open(LAUNCH_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model = (cfg.get("model") or "musetalk").strip().lower()
        return model if model in ("musetalk", "wav2lip", "ultralight") else "musetalk"
    except Exception:
        return "musetalk"


def _write_launch_model(model: str) -> None:
    model = (model or "musetalk").strip().lower()
    if model not in ("musetalk", "wav2lip", "ultralight"):
        model = "musetalk"
    with open(LAUNCH_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"model": model}, f)


def _avatar_is_complete(avatar_dir: Path, model: str) -> bool:
    if not avatar_dir.is_dir():
        return False
    if model == "musetalk":
        required_paths = [
            avatar_dir / "full_imgs",
            avatar_dir / "coords.pkl",
            avatar_dir / "latents.pt",
            avatar_dir / "mask_coords.pkl",
            avatar_dir / "mask",
        ]
        return all(path.exists() for path in required_paths)
    if model == "wav2lip":
        required_paths = [
            avatar_dir / "full_imgs",
            avatar_dir / "face_imgs",
            avatar_dir / "coords.pkl",
        ]
        return all(path.exists() for path in required_paths)
    if model == "ultralight":
        required_paths = [
            avatar_dir / "full_imgs",
            avatar_dir / "face_imgs",
            avatar_dir / "coords.pkl",
            avatar_dir / "ultralight.pth",
        ]
        return all(path.exists() for path in required_paths)
    return False


def _list_avatars(model: str) -> list[dict]:
    if not AVATAR_ROOT.exists():
        return []
    avatars = []
    for avatar_dir in sorted(AVATAR_ROOT.iterdir()):
        if not _avatar_is_complete(avatar_dir, model):
            continue
        avatars.append({"avatar_id": avatar_dir.name, "path": str(avatar_dir)})
    return avatars


def _sanitize_avatar_id(raw_value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw_value or "").strip())
    value = value.strip(".-_")
    return value[:80]


async def avatars(request):
    model = (request.query.get("model") or "musetalk").strip().lower()
    return json_ok(data={"model": model, "avatars": _list_avatars(model)})


async def create_musetalk_avatar(request):
    try:
        from avatars.musetalk import genavatar as musetalk_genavatar

        reader = await request.multipart()
        fields = {}
        upload_path = None
        upload_name = None

        temp_dir = AVATAR_ROOT / ".uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)

        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                upload_name = part.filename or "avatar_upload"
                suffix = Path(upload_name).suffix or ".bin"
                upload_path = temp_dir / f"musetalk_{os.getpid()}_{int(asyncio.get_event_loop().time() * 1000)}{suffix}"
                with upload_path.open("wb") as f:
                    while True:
                        chunk = await part.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)
            else:
                fields[part.name] = (await part.text()).strip()

        avatar_id = _sanitize_avatar_id(fields.get("avatar_id") or "")
        if not avatar_id:
            base_name = Path(upload_name or "avatar").stem
            avatar_id = _sanitize_avatar_id(f"{base_name}-musetalk") or "musetalk-avatar"
        if upload_path is None or not upload_path.exists():
            return json_error("missing uploaded file")

        version = (fields.get("version") or "v15").strip() or "v15"
        parsing_mode = (fields.get("parsing_mode") or "jaw").strip() or "jaw"
        bbox_shift = int(fields.get("bbox_shift") or 0)
        extra_margin = int(fields.get("extra_margin") or 10)
        gpu_id = int(fields.get("gpu_id") or getattr(request.app["opt"], "gpu_id", 0))
        left_cheek_width = int(fields.get("left_cheek_width") or 90)
        right_cheek_width = int(fields.get("right_cheek_width") or 90)

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            musetalk_genavatar.create_musetalk_human,
            str(upload_path),
            avatar_id,
            256,
            version,
            bbox_shift,
            extra_margin,
            parsing_mode,
            gpu_id,
            left_cheek_width,
            right_cheek_width,
        )

        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass

        return json_ok(data={"avatar_id": avatar_id, "model": "musetalk"})
    except Exception as e:
        logger.exception("create_musetalk_avatar exception:")
        return json_error(str(e))


async def create_wav2lip_avatar(request):
    try:
        from avatars.wav2lip import genavatar as wav2lip_genavatar

        reader = await request.multipart()
        fields = {}
        upload_path = None
        upload_name = None

        temp_dir = AVATAR_ROOT / ".uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)

        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "file":
                upload_name = part.filename or "avatar_upload"
                suffix = Path(upload_name).suffix or ".bin"
                upload_path = temp_dir / f"wav2lip_{os.getpid()}_{int(asyncio.get_event_loop().time() * 1000)}{suffix}"
                with upload_path.open("wb") as f:
                    while True:
                        chunk = await part.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)
            else:
                fields[part.name] = (await part.text()).strip()

        avatar_id = _sanitize_avatar_id(fields.get("avatar_id") or "")
        if not avatar_id:
            base_name = Path(upload_name or "avatar").stem
            avatar_id = _sanitize_avatar_id(f"{base_name}-wav2lip") or "wav2lip-avatar"
        if upload_path is None or not upload_path.exists():
            return json_error("missing uploaded file")

        # 256 matches the wav2lip.pth checkpoint (wav2lip_v2 trains on 256x256);
        # 96-sized face crops crash the conv stack at inference. See
        # avatars/wav2lip_avatar.py WAV2LIP_FACE_RES.
        img_size = int(fields.get("img_size") or 256)
        face_det_batch_size = int(fields.get("face_det_batch_size") or 16)
        nosmooth = (fields.get("nosmooth") or "0").strip().lower() in ("1", "true", "yes", "on")
        pads_raw = (fields.get("pads") or "0 10 0 0").replace(",", " ").split()
        try:
            pads = [int(x) for x in pads_raw[:4]]
            while len(pads) < 4:
                pads.append(0)
        except ValueError:
            pads = [0, 10, 0, 0]
        opt = request.app.get("opt")
        gpu_id = int(fields.get("gpu_id") or (getattr(opt, "gpu_id", 0) if opt else 0))

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            wav2lip_genavatar.create_wav2lip_human,
            str(upload_path),
            avatar_id,
            img_size,
            tuple(pads),
            face_det_batch_size,
            nosmooth,
            gpu_id,
        )

        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass

        return json_ok(data={"avatar_id": avatar_id, "model": "wav2lip"})
    except Exception as e:
        logger.exception("create_wav2lip_avatar exception:")
        return json_error(str(e))


async def health(request):
    """Liveness probe used by the frontend while waiting for a restart."""
    return json_ok(data={"ok": True})


async def server_info(request):
    opt = request.app.get("opt")
    running = getattr(opt, "model", None) or _read_launch_model()
    return json_ok(data={
        "running_model": running,
        "config_model": _read_launch_model(),
        "listenport": getattr(opt, "listenport", 8010),
    })


async def restart_server(request):
    """Switch the running server's model.

    Writes the requested model to launch_config.json, drops a .restart_requested
    flag, and exits the process (os._exit after a short delay so the response is
    flushed). The PowerShell supervisor sees the exit + flag and relaunches
    app.py with the new --model. The browser polls GET /server/info and reloads
    once the new server reports the requested model.
    """
    try:
        params = {}
        try:
            params = await request.json()
        except Exception:
            params = {}
        model = (params.get("model") or "").strip().lower()
        if model:
            _write_launch_model(model)
        try:
            RESTART_FLAG_PATH.write_text("1", encoding="utf-8")
        except Exception:
            pass
        target = _read_launch_model()
        logger.info("restart_server: exiting to relaunch as model=%s", target)
        loop = asyncio.get_running_loop()
        loop.call_later(0.5, lambda: os._exit(0))
        return json_ok(data={"restarting": True, "model": target})
    except Exception as e:
        logger.exception("restart_server exception:")
        return json_error(str(e))

def get_session(request, sessionid: str):
    """从 app 中获取 session 实例"""
    return session_manager.get_session(sessionid)

# ─── 路由处理函数 ──────────────────────────────────────────────────────────

async def human(request):
    """文本输入（echo/chat 模式），支持 voice/emotion 参数"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        if params.get('interrupt'):
            avatar_session.flush_talk()

        datainfo = {}
        if params.get('tts'):  # tts 参数透传（voice, emotion 等）
            datainfo['tts'] = params.get('tts')

        if params['type'] == 'echo':
            chat_history_store.add_user_turn(sessionid, params['text'], opt=avatar_session.opt, params=params)
            avatar_session.put_msg_txt_chunked(
                params['text'],
                datainfo,
                max_chunk_chars=params.get('max_chunk_chars'),
            )
        elif params['type'] == 'chat':
            chat_history_store.add_user_turn(sessionid, params['text'], opt=avatar_session.opt, params=params)
            llm_enqueue = request.app.get("llm_enqueue_response")
            if llm_enqueue:
                accepted = bool(llm_enqueue(params['text'], avatar_session, datainfo))
                if not accepted:
                    logger.warning("llm enqueue rejected: session=%s", sessionid)
            else:
                llm_response = request.app.get("llm_response")
                if llm_response:
                    asyncio.get_event_loop().run_in_executor(
                        None, llm_response, params['text'], avatar_session, datainfo
                    )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """打断当前说话"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.flush_talk()
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def humanaudio(request):
    """上传音频文件"""
    try:
        form = await request.post()
        sessionid = str(form.get('sessionid', ''))
        fileobj = form["file"]
        filebytes = fileobj.file.read()

        datainfo = {}

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.put_audio_file(filebytes, datainfo)
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """设置自定义状态（动作编排）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """录制控制"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        if params['type'] == 'start_record':
            avatar_session.start_recording()
        elif params['type'] == 'end_record':
            avatar_session.stop_recording()
        return json_ok()
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


async def is_speaking(request):
    """查询是否正在说话"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    return json_ok(data=avatar_session.is_speaking())



async def play_script(request):
    """Receive a script text and enqueue lines sequentially for the avatar to speak."""
    try:
        params: dict = await request.json()
        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        raw_script: str = params.get('script', '')
        split_by: str = params.get('split_by', 'sentence')
        if not raw_script:
            return json_error("script is empty")

        if split_by == 'line':
            lines = [line.strip() for line in raw_script.splitlines() if line.strip()]
        elif split_by == 'sentence':
            # Split by sentence-ending punctuation (supports Vietnamese/Chinese/English)
            chunks = re.split(r'(?<=[.!?。！？])\s+', raw_script)
            lines = [c.strip() for c in chunks if c.strip()]
        else:
            lines = [raw_script.strip()]

        total = len(lines)
        logger.info('play_script session=%s lines=%d split_by=%s', sessionid, total, split_by)

        for text in lines:
            avatar_session.put_msg_txt_chunked(text, {})

        return json_ok(data={"lines": total, "split_by": split_by})
    except Exception as e:
        logger.exception('play_script exception:')
        return json_error(str(e))

# ─── 路由注册 ──────────────────────────────────────────────────────────────

def setup_routes(app):
    """注册所有路由到 aiohttp app"""
    app.router.add_get("/avatars", avatars)
    app.router.add_post("/avatars/create_musetalk", create_musetalk_avatar)
    app.router.add_post("/avatars/create_wav2lip", create_wav2lip_avatar)
    app.router.add_get("/health", health)
    app.router.add_get("/server/info", server_info)
    app.router.add_post("/server/restart", restart_server)
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_post("/play_script", play_script)
    app.router.add_static('/', path='web')

