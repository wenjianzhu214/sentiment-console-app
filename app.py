# -*- coding: utf-8 -*-
"""中文情感分析 · 训练控制台（Streamlit 版）。

功能：账号登录 -> 参数配置 -> 后台训练与实时监控 -> 模型试用 -> 账号管理。
所有训练与推理都在运行本程序的电脑上完成，不上传任何数据。
"""
from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path


def _running_under_streamlit() -> bool:
    """判断当前是否由 streamlit run 启动（存在脚本运行上下文）。"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        try:
            ctx = get_script_run_ctx(suppress_warning=True)
        except TypeError:  # 旧版本没有 suppress_warning 参数
            ctx = get_script_run_ctx()
        return ctx is not None
    except Exception:  # noqa: BLE001
        return False


def _wait_for_port(port: int, timeout: float = 30.0) -> bool:
    """等待本地端口可连接，避免浏览器打开过早出现无法访问。"""
    import socket

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _lan_address() -> str:
    """取本机局域网地址，方便把页面分享给同一网络下的其他人。"""
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _launch_via_streamlit() -> None:
    """把当前脚本交给 streamlit 启动，并自动打开浏览器。"""
    import subprocess
    import webbrowser

    # 首次运行 streamlit 会交互式询问邮箱，预写空配置避免阻塞
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        try:
            cred.parent.mkdir(parents=True, exist_ok=True)
            cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
        except OSError:
            pass

    url = "http://localhost:8501"
    print(f"正在启动服务，稍后自动打开：{url}")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            os.path.abspath(__file__),
            "--server.headless",
            "true",
            "--server.port",
            "8501",
            "--server.address",
            "0.0.0.0",
            "--server.enableStaticServing",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ]
    )
    try:
        if _wait_for_port(8501):
            webbrowser.open(url)
            print(f"同一局域网内的其他设备可访问：http://{_lan_address()}:8501")
        else:
            print(f"服务启动超时，请手动访问：{url}")
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


# 兼容直接运行：python app.py 时自动改用 streamlit run 启动
if __name__ == "__main__" and not _running_under_streamlit():
    _launch_via_streamlit()
    sys.exit(0)

import pandas as pd
import streamlit as st

import auth
import training_service as ts
from config import (
    APP_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_OUTPUT_DIR,
    PROJECT_ROOT,
    TrainConfig,
    cuda_available,
    resolve,
    resolve_output,
)
from resources import is_local_dataset, is_local_model, load_dataset_any

st.set_page_config(page_title="中文情感分析 · 训练控制台", layout="wide")

HELP_FILE = APP_DIR / "docs" / "使用说明.md"
MEDIA_BG = "app/static/assets/login-bg.mp4"
MEDIA_COVER = "app/static/assets/login-cover.jpg"
COVER_FILE = APP_DIR / "static" / "assets" / "login-cover.jpg"


# ==================== 通用样式 ====================
st.markdown(
    """
<style>
    :root { --ink:#0f172a; --muted:#6b7280; --line:#e8eaee; --accent:#2563eb; }

    .block-container { padding-top: 2.2rem; max-width: 1280px; }
    h1, h2, h3, h4 { color: var(--ink); letter-spacing: .2px; }
    hr { border-color: var(--line); }

    .app-head {
        display:flex; align-items:flex-end; justify-content:space-between;
        padding-bottom:14px; border-bottom:1px solid var(--line); margin-bottom:18px;
    }
    .app-head h1 { font-size:22px; font-weight:650; margin:0; }
    .app-head p { margin:6px 0 0; font-size:13px; color:var(--muted); }
    .app-head .who { font-size:12.5px; color:var(--muted); }

    .section-title {
        font-size:12px; font-weight:600; color:var(--muted);
        letter-spacing:1px; margin:16px 0 8px;
    }

    .metric-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:4px 0 16px; }
    .metric { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
    .metric .k { font-size:12px; color:var(--muted); }
    .metric .v { font-size:23px; font-weight:650; color:var(--ink); margin-top:6px;
                 font-variant-numeric: tabular-nums; }

    .status { font-size:13px; color:var(--ink); display:inline-flex; align-items:center; gap:7px; }
    .status .dot { width:8px; height:8px; border-radius:50%; display:inline-block; }

    .result-box {
        background:#fff; border:1px solid var(--line); border-radius:12px;
        padding:16px 18px; margin:10px 0 14px;
    }
    .result-box .k { font-size:12px; color:var(--muted); }
    .result-box .v { font-size:26px; font-weight:700; margin-top:6px; }
    .result-box .c { font-size:13px; color:var(--muted); margin-left:10px; }

    div.stButton > button, div.stFormSubmitButton > button {
        background:#0f172a; color:#fff; border:0; border-radius:10px;
        height:40px; font-weight:600; font-size:14px;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover { background:#1e293b; color:#fff; }
    div.stButton > button[kind="secondary"] {
        background:#fff; color:#0f172a; border:1px solid #d9dde3;
    }
    div.stButton > button[kind="secondary"]:hover { background:#f4f5f7; color:#0f172a; }

    button[data-baseweb="tab"] { font-size:14px; }
    div[data-baseweb="tab-highlight"] { background:#0f172a; }
    div[data-baseweb="tab-border"] { background:var(--line); }

    section[data-testid="stSidebar"] {
        background:#f7f8fa; border-right:1px solid var(--line); width:340px !important;
    }
    section[data-testid="stSidebar"] .stTextInput input,
    section[data-testid="stSidebar"] .stNumberInput input { font-size:13.5px; }

    div[data-testid="stCode"] pre { font-size:11.5px; line-height:1.55; }

    @media (max-width: 900px) {
        .metric-grid { grid-template-columns:repeat(2,1fr); }
    }
</style>
""",
    unsafe_allow_html=True,
)

LOGIN_CSS = """
<style>
    [data-testid="stHeader"] { display:none; }
    [data-testid="stSidebar"] { display:none; }
    .block-container { padding:0 !important; max-width:100% !important; }
    [data-testid="stAppViewContainer"] { background:#eaf3fc; }

    .login-bg { position:fixed; inset:0; z-index:0; }
    .login-bg video { width:100%; height:100%; object-fit:cover; display:block; }

    /* 登录卡片按原视频 1930x1080 中卡片的坐标等比定位：left 180、top 264、宽 560、高 554 */
    div[data-testid="stForm"] {
        position:fixed;
        left:calc(50vw - 0.40674 * max(100vw, 177.78vh));
        top:calc(50vh - 0.25556 * max(100vh, 56.25vw));
        width:calc(0.29016 * max(100vw, 177.78vh));
        height:calc(0.51296 * max(100vh, 56.25vw));
        overflow:hidden;
        background:#fff; border:0; border-radius:20px;
        box-shadow:0 24px 60px rgba(19,74,146,.20);
        z-index:2;
    }
    div[data-testid="stForm"] form,
    div[data-testid="stForm"] > div {
        height:100%;
        display:flex; flex-direction:column; justify-content:space-evenly;
        padding:min(6%, 26px) min(9%, 34px);
    }
    div[data-testid="stForm"] label { display:none; }
    .login-title {
        font-size:24px; font-weight:700; color:#16233a; text-align:center;
        letter-spacing:2px; margin:0;
    }
    div[data-testid="stForm"] div[data-testid="stTextInput"] { margin:0; }
    div[data-testid="stForm"] div[data-baseweb="input"] {
        background:#f3f7fc !important; border:1px solid #e3edf8 !important;
        border-radius:23px !important; height:46px; min-height:46px; padding:0 14px;
    }
    div[data-testid="stForm"] div[data-baseweb="input"]:focus-within {
        background:#fff !important; border-color:#c3daf6 !important;
    }
    div[data-testid="stForm"] input {
        background:transparent !important; border:0 !important;
        height:44px !important; padding:0 6px !important;
        font-size:15px !important; color:#1b2b44 !important;
    }
    div[data-testid="stFormSubmitButton"] { width:100%; }
    div[data-testid="stFormSubmitButton"] button {
        width:100% !important; height:46px; border-radius:23px; margin:0;
        background:linear-gradient(96deg,#2f7cf6,#41c6f0) !important; color:#fff !important;
        font-size:15px; letter-spacing:6px; font-weight:600;
    }
    .login-error { color:#c0392b; font-size:13px; text-align:center; min-height:16px; margin:0; }
    .login-foot {
        position:fixed; left:0; right:0; bottom:14px; z-index:2;
        text-align:center; font-size:12px; color:rgba(20,43,70,.45);
    }

    @media (max-aspect-ratio: 7/5), (max-width: 820px) {
        div[data-testid="stForm"] {
            left:50%; top:50%; transform:translate(-50%,-50%);
            width:min(360px, 88vw); height:auto; min-height:360px;
            padding:26px 24px 22px; border-radius:16px;
        }
        div[data-testid="stForm"] form,
        div[data-testid="stForm"] > div { padding:0; gap:10px; }
        .login-title { font-size:21px; }
        div[data-testid="stForm"] input { height:44px !important; }
        div[data-testid="stFormSubmitButton"] > button { height:44px; }
    }

    /* 云端无静态资源服务时，用内嵌封面做背景并缓慢推镜，避免画面发死 */
    .login-bg--still {
        background-size:cover; background-position:center;
        animation:kenburns 26s ease-in-out infinite alternate;
    }
    @keyframes kenburns {
        from { transform:scale(1); }
        to { transform:scale(1.08); }
    }
</style>
"""


def unpack_zip(uploaded, prefix: str) -> tuple[str, str]:
    """把上传的压缩包解压到临时目录，返回 (目录, 错误信息)。"""
    import io
    import tempfile
    import zipfile

    try:
        target = Path(tempfile.mkdtemp(prefix=f"sentiment_{prefix}_"))
        with zipfile.ZipFile(io.BytesIO(uploaded.getvalue())) as zf:
            for name in zf.namelist():
                if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                    return "", "压缩包内包含非法路径，已拒绝解压"
            zf.extractall(target)
        # 常见压缩包会多套一层同名目录，这里自动下钻一层
        entries = [p for p in target.iterdir() if not p.name.startswith("__MACOSX")]
        if len(entries) == 1 and entries[0].is_dir() and not (target / "config.json").exists():
            return str(entries[0]), ""
        return str(target), ""
    except Exception as e:  # noqa: BLE001
        return "", f"解压失败：{type(e).__name__}: {e}"


def sanitize(text: str) -> str:
    """隐藏本机绝对路径，避免页面泄露个人信息。"""
    s = str(text)
    s = s.replace(str(PROJECT_ROOT), "项目根目录")
    s = s.replace(str(Path.home()), "用户目录")
    return s


def load_help() -> str:
    try:
        return HELP_FILE.read_text(encoding="utf-8")
    except OSError:
        return "使用说明文件缺失，请检查 `docs/使用说明.md`。"


def resource_status(model_dir: str, data_dir: str) -> tuple[bool, bool]:
    """返回模型、数据集是否已就绪（未就绪时提示上传，不会联网下载）。"""
    return is_local_model(model_dir), is_local_dataset(data_dir)


def admin_bootstrap_password() -> str:
    """默认管理员密码：优先用 Streamlit secrets，其次环境变量，最后取初始值。"""
    try:
        return str(st.secrets["admin_password"])
    except Exception:  # noqa: BLE001
        return os.environ.get("APP_ADMIN_PASSWORD", "123456")


# ==================== 登录页 ====================
@st.cache_data(show_spinner=False)
def _cover_data_uri() -> str:
    """把封面图转成 data URI，云端取不到静态文件时仍能作为背景显示。"""
    try:
        raw = COVER_FILE.read_bytes()
    except OSError:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def login_background() -> str:
    """本地用视频背景；云端没有静态服务时退回内嵌封面，保证画面不变白。"""
    if auth.is_cloud():
        cover = _cover_data_uri()
        if cover:
            return f'<div class="login-bg login-bg--still" style="background-image:url({cover});"></div>'
    return (
        '<div class="login-bg">'
        f'<video autoplay muted loop playsinline poster="{MEDIA_COVER}">'
        f'<source src="{MEDIA_BG}" type="video/mp4">'
        "</video></div>"
    )


def render_login() -> None:
    st.markdown(LOGIN_CSS, unsafe_allow_html=True)
    st.markdown(login_background(), unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        st.markdown('<div class="login-title">欢迎登录</div>', unsafe_allow_html=True)
        username = st.text_input("用户名", value="", placeholder="请输入用户名")
        password = st.text_input("密码", value="", type="password", placeholder="请输入密码")
        st.markdown(
            f'<div class="login-error">{st.session_state.get("login_error", "")}</div>',
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button("登 录", use_container_width=True)

    st.markdown(
        '<div class="login-foot">账号由管理员统一分配 · '
        + ("训练与推理在云端执行" if auth.is_cloud() else "训练与推理均在本机执行")
        + "</div>",
        unsafe_allow_html=True,
    )

    if submitted:
        account = auth.verify(username, password)
        if account:
            st.session_state["user"] = account
            st.session_state["login_error"] = ""
            st.rerun()
        else:
            st.session_state["login_error"] = "账号或密码不正确，或账号已被停用"
            st.rerun()


def render_locked(reason: str) -> None:
    """账号文件校验失败时的提示页（不显示登录框）。"""
    st.markdown(
        f"""
<div style="max-width:540px;margin:16vh auto;padding:30px 32px;border:1px solid #e2e8f0;
            border-radius:14px;background:#fff;font-family:'Microsoft YaHei',sans-serif;">
  <div style="font-size:20px;font-weight:700;color:#0f172a;">账号数据无法通过校验</div>
  <p style="margin:12px 0 0;color:#475569;line-height:1.9;font-size:14px;">
    原因：{reason}。<br>
    账号由管理员统一分配，本机不能新增或修改账号。请向管理员重新获取安装包后再登录。
  </p>
</div>
""",
        unsafe_allow_html=True,
    )


# 启动前先校验账号文件签名：被改动或删除则直接拦住，只能用管理员分配的账号。
# 云端部署时账号写在 Streamlit Secrets 里，没有账号文件，因此跳过文件校验。
_accounts_error = None if auth.secret_users() else auth.verify_integrity()
if _accounts_error:
    render_locked(_accounts_error)
    st.stop()

if not auth.secret_users():
    auth.ensure_admin(password=admin_bootstrap_password())
if "user" not in st.session_state:
    render_login()
    st.stop()

USER = st.session_state["user"]
USERNAME = USER["username"]
IS_ADMIN = USER.get("role") == "admin"


# ==================== 侧边栏：账号与训练配置 ====================
snap = ts.snapshot(USERNAME)
running = ts.is_running()
running_by = ts.running_user()
my_running = bool(running and running_by == USERNAME)

st.session_state.setdefault("cfg_model_dir", DEFAULT_MODEL_DIR)
st.session_state.setdefault("cfg_data_dir", DEFAULT_DATA_DIR)
st.session_state.setdefault("cfg_output_dir", DEFAULT_OUTPUT_DIR)

with st.sidebar:
    st.markdown(f"#### {USER['username']}")
    st.caption("管理员" if IS_ADMIN else "普通账号")
    if st.button("退出登录", use_container_width=True, type="secondary"):
        # 换人登录时清掉上一个账号的上传路径与试用记录，避免串用别人的资源
        for key in ("user", "cfg_model_dir", "cfg_data_dir", "cfg_output_dir",
                    "upl_model_name", "upl_data_name", "trial_text", "trial_history", "last_pred"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.markdown('<div class="section-title">资源</div>', unsafe_allow_html=True)

    with st.expander("上传模型 / 数据集", expanded=False):
        st.caption("压缩包解压到临时目录，上传后立即生效；应用重启或休眠后会丢失，需要重新上传。")
        model_zip = st.file_uploader("模型压缩包（zip，含 config.json 与权重）", type="zip", key="upl_model")
        if model_zip and st.session_state.get("upl_model_name") != model_zip.name:
            path, err = unpack_zip(model_zip, "model")
            if err:
                st.error(err)
            elif not (Path(path) / "config.json").exists():
                st.error("压缩包里没有找到 config.json，请打包 HuggingFace 模型目录本身")
            else:
                st.session_state["cfg_model_dir"] = path
                st.session_state["upl_model_name"] = model_zip.name
                st.success(f"模型已就绪：{Path(path).name}")

        data_zip = st.file_uploader("数据集压缩包（zip，save_to_disk 目录）", type="zip", key="upl_data")
        if data_zip and st.session_state.get("upl_data_name") != data_zip.name:
            path, err = unpack_zip(data_zip, "data")
            if err:
                st.error(err)
            elif not (Path(path) / "dataset_dict.json").exists():
                st.error("压缩包里没有 dataset_dict.json，请上传 save_to_disk 格式的数据集目录")
            else:
                st.session_state["cfg_data_dir"] = path
                st.session_state["upl_data_name"] = data_zip.name
                st.success(f"数据集已就绪：{Path(path).name}")

        st.caption("不联网下载：请在这里上传自己的模型与数据集，上传后仅当前账号可见。")

    st.divider()
    st.markdown('<div class="section-title">训练配置</div>', unsafe_allow_html=True)

    with st.form("train_form"):
        st.markdown('<div class="section-title">资源路径</div>', unsafe_allow_html=True)
        model_dir = st.text_input("模型目录", key="cfg_model_dir",
                                  help="安装包自带的模型目录，或上传后自动填入的临时目录")
        data_dir = st.text_input("数据集目录", key="cfg_data_dir",
                                 help="安装包自带的数据集目录，或上传后自动填入的临时目录")
        output_dir = st.text_input("输出目录", key="cfg_output_dir",
                                   help="训练结果保存位置，相对项目根目录")

        st.markdown('<div class="section-title">数据规模</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        train_size = c1.number_input("训练样本量", min_value=1, max_value=100000, value=400, step=100)
        test_size = c2.number_input("测试样本量", min_value=1, max_value=100000, value=200, step=50)

        st.markdown('<div class="section-title">超参数</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        epochs = c3.number_input("训练轮次", min_value=0.1, max_value=20.0, value=1.0, step=0.5)
        lr = c4.number_input("学习率", min_value=1e-8, max_value=1.0, value=1e-4, step=1e-5, format="%g")
        c5, c6 = st.columns(2)
        train_bs = c5.number_input("训练批大小", min_value=1, max_value=512, value=8, step=1)
        eval_bs = c6.number_input("评估批大小", min_value=1, max_value=512, value=8, step=1)
        c7, c8 = st.columns(2)
        weight_decay = c7.number_input("权重衰减", min_value=0.0, max_value=1.0, value=0.01, step=0.01, format="%g")
        max_length = c8.number_input("最大序列长度", min_value=8, max_value=512, value=128, step=16)

        st.markdown('<div class="section-title">评估与保存</div>', unsafe_allow_html=True)
        c9, c10 = st.columns(2)
        eval_strategy = c9.selectbox("评估策略", ["steps", "epoch", "no"], index=0)
        eval_steps = c10.number_input("每 N 步评估", min_value=1, max_value=5000, value=20, step=5)
        c11, c12 = st.columns(2)
        save_strategy = c11.selectbox("保存策略", ["no", "epoch", "steps"], index=0)
        save_steps = c12.number_input("每 N 步保存", min_value=1, max_value=5000, value=50, step=10)

        st.markdown('<div class="section-title">其它</div>', unsafe_allow_html=True)
        c13, c14 = st.columns(2)
        seed = c13.number_input("随机种子", min_value=0, max_value=99999, value=2024, step=1)
        use_cuda = c14.checkbox("使用 GPU", value=cuda_available(),
                                help="没有检测到 GPU 时会自动使用 CPU")

        model_ok, data_ok = resource_status(model_dir, data_dir)
        submitted = st.form_submit_button("开始训练", use_container_width=True, disabled=running)

    b1, b2 = st.columns(2)
    check_clicked = b1.button("检查资源", use_container_width=True, disabled=running)
    if my_running and b2.button("停止训练", use_container_width=True, type="secondary"):
        ts.request_stop(USERNAME)

    if running and not my_running:
        st.caption(f"账号「{running_by}」正在训练，同一时间只能运行一个任务，请等它结束。")

    if not (model_ok and data_ok):
        missing = "、".join(
            [name for name, ok in (("模型", model_ok), ("数据集", data_ok)) if not ok]
        )
        st.caption(f"本机未找到{missing}，请在上方「上传模型 / 数据集」里上传后再训练。")

    if check_clicked:
        probe = TrainConfig(model_dir=model_dir, data_dir=data_dir, output_dir=output_dir,
                            train_size=int(train_size), test_size=int(test_size)).validate()
        if probe:
            for msg in probe:
                st.error(msg)
        else:
            try:
                ds = load_dataset_any(data_dir)
                info = {name: len(split) for name, split in ds.items()}
                st.success(f"数据集可用：训练 {info.get('train', 0)} 条 / 测试 {info.get('test', 0)} 条")
            except Exception as e:  # noqa: BLE001
                st.error(sanitize(f"读取数据集失败：{type(e).__name__}: {e}"))

    if submitted:
        cfg = TrainConfig(
            model_dir=model_dir.strip(),
            data_dir=data_dir.strip(),
            output_dir=output_dir.strip(),
            owner=USERNAME,
            train_size=int(train_size),
            test_size=int(test_size),
            num_train_epochs=float(epochs),
            learning_rate=float(lr),
            weight_decay=float(weight_decay),
            train_batch_size=int(train_bs),
            eval_batch_size=int(eval_bs),
            eval_steps=int(eval_steps),
            save_steps=int(save_steps),
            eval_strategy=eval_strategy,
            save_strategy=save_strategy,
            max_length=int(max_length),
            seed=int(seed),
            use_cuda=bool(use_cuda),
        )
        errors = cfg.validate()
        if errors:
            for msg in errors:
                st.error(msg)
        else:
            if ts.start_training(cfg, USERNAME):
                st.success("训练已启动，结果只保存在本账号的模型目录")
            else:
                st.warning(f"账号「{running_by}」的训练任务正在运行，请等它结束再开始")

# ==================== 主区域 ====================
snap = ts.snapshot(USERNAME)
st.markdown(
    f"""
<div class="app-head">
  <div>
    <h1>中文情感分析 · 训练控制台</h1>
    <p>在左侧配置参数，训练过程与评估结果在此实时更新</p>
  </div>
  <div class="who">当前账号：{USER['username']}</div>
</div>
""",
    unsafe_allow_html=True,
)

TABS = ["训练监控", "模型试用", "使用说明"] + (["账号管理"] if IS_ADMIN else [])
tab_items = st.tabs(TABS)
tab_monitor, tab_trial, tab_help = tab_items[0], tab_items[1], tab_items[2]
tab_admin = tab_items[3] if IS_ADMIN else None

STATUS_META = {
    "idle": ("空闲", "#6b7280"),
    "preparing": ("准备中", "#2563eb"),
    "training": ("训练中", "#2563eb"),
    "evaluating": ("评估中", "#7c3aed"),
    "finished": ("已完成", "#16a34a"),
    "failed": ("失败", "#dc2626"),
    "stopped": ("已停止", "#d97706"),
}


def status_html(status: str) -> str:
    text, color = STATUS_META.get(status, (status, "#6b7280"))
    return f'<span class="status"><span class="dot" style="background:{color}"></span>{text}</span>'


# ---------- 训练监控 ----------
with tab_monitor:
    model_ok, data_ok = resource_status(model_dir, data_dir)
    if not (model_ok and data_ok):
        st.info("本机没有找到模型或数据集。程序不联网下载，请在左侧「上传模型 / 数据集」上传后使用。")
        with st.expander("查看资源说明"):
            st.markdown(load_help())

    st.markdown(
        f"""
<div class="metric-grid">
  <div class="metric"><div class="k">状态</div><div class="v" style="font-size:17px">{status_html(snap['status'])}</div></div>
  <div class="metric"><div class="k">阶段</div><div class="v" style="font-size:17px">{snap['stage']}</div></div>
  <div class="metric"><div class="k">用时</div><div class="v">{snap['elapsed']:.1f} s</div></div>
  <div class="metric"><div class="k">进度</div><div class="v">{snap['progress'] * 100:.1f}%</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.progress(min(max(snap["progress"], 0.0), 1.0))

    if snap["dataset_info"]:
        di = snap["dataset_info"]
        st.caption(
            f"数据：训练 {di['train_used']}/{di['train_available']} 条，"
            f"测试 {di['test_used']}/{di['test_available']} 条"
        )

    history = snap["history"]
    loss_rows = [{"step": r["step"], "loss": r["loss"]} for r in history if "loss" in r]
    acc_rows = [{"step": r["step"], "accuracy": r["eval_accuracy"]} for r in history if "eval_accuracy" in r]
    eval_loss_rows = [{"step": r["step"], "eval_loss": r["eval_loss"]} for r in history if "eval_loss" in r]
    last_lr = next((r.get("learning_rate") for r in reversed(history) if "learning_rate" in r), None)
    last_step = history[-1]["step"] if history else 0
    loss_text = f"{loss_rows[-1]['loss']:.4f}" if loss_rows else "—"
    acc_text = f"{acc_rows[-1]['accuracy']:.4f}" if acc_rows else "—"
    lr_text = f"{last_lr:.2e}" if last_lr is not None else "—"

    st.markdown(
        f"""
<div class="metric-grid">
  <div class="metric"><div class="k">当前 step</div><div class="v">{last_step}</div></div>
  <div class="metric"><div class="k">训练损失</div><div class="v">{loss_text}</div></div>
  <div class="metric"><div class="k">验证准确率</div><div class="v">{acc_text}</div></div>
  <div class="metric"><div class="k">学习率</div><div class="v">{lr_text}</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    if snap["status"] == "failed":
        st.error(sanitize(f"训练出错：{snap['error']}"))
        if snap["traceback_text"]:
            with st.expander("查看完整报错", expanded=True):
                st.code(sanitize(snap["traceback_text"]), language="text")
    elif snap["status"] == "finished":
        st.success("训练已完成，可切换到「模型试用」测试效果")
        if snap["metrics"]:
            mm = {k: v for k, v in snap["metrics"].items() if "runtime" not in k}
            st.markdown('<div class="section-title">最终评估指标</div>', unsafe_allow_html=True)
            cols = st.columns(len(mm)) if mm else []
            for col, (k, v) in zip(cols, mm.items()):
                col.metric(k, f"{v:.4f}" if isinstance(v, float) else v)
    elif snap["status"] == "stopped":
        st.warning("训练已停止")
    elif snap["status"] == "idle" and not history:
        st.info("在左侧配置参数后点击「开始训练」，这里会实时显示进度、指标与日志")

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown('<div class="section-title">损失曲线</div>', unsafe_allow_html=True)
        if loss_rows or eval_loss_rows:
            merged = pd.merge(
                pd.DataFrame(loss_rows).rename(columns={"loss": "训练损失"}) if loss_rows
                else pd.DataFrame(columns=["step", "训练损失"]),
                pd.DataFrame(eval_loss_rows).rename(columns={"eval_loss": "验证损失"}) if eval_loss_rows
                else pd.DataFrame(columns=["step", "验证损失"]),
                on="step", how="outer",
            ).sort_values("step").set_index("step")
            st.line_chart(merged, height=240)
        else:
            st.caption("暂无数据")
    with ch2:
        st.markdown('<div class="section-title">验证准确率曲线</div>', unsafe_allow_html=True)
        if acc_rows:
            st.line_chart(pd.DataFrame(acc_rows).set_index("step"), height=240)
        else:
            st.caption("暂无数据")

    st.markdown('<div class="section-title">训练日志</div>', unsafe_allow_html=True)
    with st.container(height=260, border=True):
        logs = snap["logs"]
        st.code(sanitize("\n".join(reversed(logs[-400:]))) if logs else "（暂无日志）", language="text")

# ---------- 模型试用 ----------
with tab_trial:
    own_model_dir = resolve_output(DEFAULT_OUTPUT_DIR) / USERNAME / "best_model"
    if not snap["model_ready"]:
        st.info("本账号还没有可用的模型：请先完成一次训练，或加载本账号之前训练好的模型")
        ckpt = st.text_input("本账号已训练模型目录", value=str(own_model_dir))
        if st.button("加载该模型用于推理"):
            target = resolve(ckpt).resolve()
            own_root = own_model_dir.parent.resolve()
            if own_root != target and own_root not in target.parents:
                st.error("只能加载自己训练的模型：路径需在本账号的模型目录下")
            else:
                try:
                    ts.load_trained_model(str(target), USERNAME, use_cuda=False)
                    st.success("模型加载成功")
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(sanitize(f"加载失败：{type(e).__name__}: {e}"))
    else:
        st.success("模型已就绪，输入一句话即可预测情感倾向")

        samples = [
            "这家餐厅的服务态度非常好，菜品也很美味，下次还会再来！",
            "酒店房间又脏又吵，前台态度恶劣，非常失望。",
            "快递很快，包装完好，商品质量也不错。",
            "质量太差了，用了两天就坏了，客服也不理人。",
        ]
        st.markdown('<div class="section-title">示例文本</div>', unsafe_allow_html=True)
        scols = st.columns(len(samples))
        for i, (col, text) in enumerate(zip(scols, samples)):
            col.button(f"示例 {i + 1}", key=f"sample_{i}", use_container_width=True,
                       on_click=lambda t=text: st.session_state.update(trial_text=t))

        with st.form("predict_form"):
            sentence = st.text_area("输入文本", key="trial_text", height=110,
                                     value="这家餐厅的服务态度非常好，菜也很好吃！")
            do_predict = st.form_submit_button("开始预测", use_container_width=True)

        if do_predict:
            if not sentence.strip():
                st.warning("请输入一段文本")
            else:
                try:
                    result = ts.predict(sentence.strip(), USERNAME)
                    st.session_state.setdefault("trial_history", []).append(
                        {"文本": sentence.strip(), "预测": result["label"],
                         "正面概率": round(result["probs"][1], 4), "负面概率": round(result["probs"][0], 4)}
                    )
                    st.session_state["last_pred"] = (sentence.strip(), result)
                except Exception as e:  # noqa: BLE001
                    st.error(sanitize(f"预测失败：{type(e).__name__}: {e}"))

        if st.session_state.get("last_pred"):
            _, result = st.session_state["last_pred"]
            label = result["label"]
            color = "#16a34a" if label == "正面" else "#dc2626"
            st.markdown(
                f'<div class="result-box"><div class="k">预测结果</div>'
                f'<div class="v" style="color:{color}">{label}'
                f'<span class="c">置信度 {max(result["probs"]) * 100:.1f}%</span></div></div>',
                unsafe_allow_html=True,
            )
            prob_df = pd.DataFrame(
                {"情感": ["负面", "正面"], "概率": [result["probs"][0], result["probs"][1]]}
            ).set_index("情感")
            st.bar_chart(prob_df, height=200)

        if st.session_state.get("trial_history"):
            st.markdown('<div class="section-title">试用记录</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(st.session_state["trial_history"]), use_container_width=True, hide_index=True)

# ---------- 使用说明（读取资源文件） ----------
with tab_help:
    st.markdown(load_help())

# ---------- 账号管理（仅管理员） ----------
if tab_admin is not None:
    with tab_admin:
        st.markdown('<div class="section-title">现有账号</div>', unsafe_allow_html=True)
        users = auth.list_users(show_password=True)
        st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
        st.caption("仅管理员可见本页：密码为明文显示，方便你把账号分给同学；普通账号看不到这个标签页。")

        if not auth.can_manage():
            st.caption("账号由管理员统一分配，本机不开放在线新增或修改；如需调整请联系管理员重新获取安装包。")
        else:
            c_left, c_right = st.columns([1, 1])
            with c_left:
                st.markdown('<div class="section-title">新增账号</div>', unsafe_allow_html=True)
                with st.form("add_user_form", clear_on_submit=True):
                    new_name = st.text_input("用户名", placeholder="2～20 个字符")
                    new_pwd = st.text_input("初始密码", type="password", placeholder="至少 6 位")
                    new_role = st.selectbox("角色", ["user", "admin"], index=0)
                    add_clicked = st.form_submit_button("添加账号", use_container_width=True)
                if add_clicked:
                    msg = auth.add_user(new_name, new_pwd, new_role)
                    if msg:
                        st.error(msg)
                    else:
                        st.success(f"账号 {new_name.strip()} 已添加")
                        st.rerun()

            with c_right:
                st.markdown('<div class="section-title">重置密码 / 删除账号</div>', unsafe_allow_html=True)
                names = [u["username"] for u in users]
                target = st.selectbox("选择账号", names, index=0 if names else None)
                reset_pwd = st.text_input("新密码", type="password", key="reset_pwd", placeholder="至少 6 位")
                r1, r2 = st.columns(2)
                if r1.button("重置密码", use_container_width=True, type="secondary") and target:
                    msg = auth.change_password(target, reset_pwd)
                    if msg:
                        st.error(msg)
                    else:
                        st.success("密码已重置")
                if r2.button("删除账号", use_container_width=True) and target:
                    msg = auth.delete_user(target)
                    if msg:
                        st.error(msg)
                    else:
                        st.success(f"账号 {target} 已删除")
                        st.rerun()

            if auth.is_cloud():
                st.caption(
                    "云端新增的账号为临时账号，立即生效，但应用重启或休眠后会丢失；"
                    "请把新增的账号补进 Settings → Secrets。Secrets 里配置的账号永久有效。"
                )
            else:
                st.caption("账号由管理员统一录入，页面不提供注册入口；密码在本机保存一份明文供管理员查看，打包分发时会自动剔除。")

# ==================== 运行中自动刷新 ====================
if ts.is_running():
    time.sleep(0.8)
    st.rerun()
