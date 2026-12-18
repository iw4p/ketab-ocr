"""Local Persian OCR web app."""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
OUTPUT_MIME_TYPES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".epub": "application/epub+zip",
    ".html": "text/html",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
}


def _validate_upload_names(names: list[str]) -> list[str]:
    if not names:
        raise ValueError("یک فایل PDF یا تصویر صفحه انتخاب کنید.")

    suffixes = [Path(name.replace("\\", "/")).suffix.lower() for name in names]
    allowed = IMAGE_SUFFIXES | {".pdf"}
    unsupported = [Path(name.replace("\\", "/")).name for name, suffix in zip(names, suffixes) if suffix not in allowed]
    if unsupported:
        raise ValueError(f"این نوع فایل پشتیبانی نمی‌شود: {', '.join(unsupported)}")
    if any(suffix == ".pdf" for suffix in suffixes) and any(suffix != ".pdf" for suffix in suffixes):
        raise ValueError("فایل‌های PDF را جدا از تصاویر صفحه بارگذاری کنید.")

    safe_names = []
    for index, name in enumerate(names, start=1):
        basename = name.replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(basename).suffix.lower()
        stem = Path(basename).stem
        safe_stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._") or "page"
        safe_names.append(f"upload_{index:03d}_{safe_stem}{suffix}")
    return safe_names


def _uploaded_signature(uploads: list[Any]) -> tuple[tuple[str, int, str | None], ...]:
    return tuple((item.name, item.size, getattr(item, "file_id", None)) for item in uploads)


def _render_app(st: Any) -> None:
    st.set_page_config(page_title="کتاب‌خوان | Ketab OCR", page_icon="📚", layout="wide")

    @st.cache_resource(show_spinner=False)
    def cached_models(english_reader: bool) -> Any:
        from ketab_ocr.book.convert import load_models

        return load_models(english=english_reader)

    st.markdown(
        """
        <style>
        :root { color-scheme: light; }
        .stApp {
            direction: rtl;
            --background-color: #f6f8f7;
            --secondary-background-color: #ffffff;
            --text-color: #172a27;
            --primary-color: #16745f;
            background:
                radial-gradient(ellipse at 92% 0%, rgba(32, 132, 112, .11), transparent 32rem),
                #f6f8f7;
            color: #172a27;
            font-family: "Segoe UI", Tahoma, sans-serif;
        }
        .block-container { max-width: 1080px; padding: 2.5rem 1.5rem 4rem; }
        [data-testid="stHeader"] { background: transparent; }
        .hero {
            position: relative; overflow: hidden; padding: 2.2rem 2.4rem;
            border: 1px solid #dce8e3; border-radius: 24px;
            background: linear-gradient(120deg, #fff 25%, #edf7f3);
            box-shadow: 0 16px 42px rgba(27, 62, 53, .07);
        }
        .eyebrow {
            color: #15715f; font-size: .82rem; font-weight: 750;
            letter-spacing: .04em; margin-bottom: .8rem;
        }
        .hero h1 { color: #142c27; font-size: clamp(2rem, 5vw, 3.25rem); line-height: 1.25; margin: 0; }
        .hero p { color: #50635e; font-size: 1.05rem; line-height: 1.9; margin: .8rem 0 0; max-width: 670px; }
        .feature-row { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.35rem; }
        .feature {
            padding: .4rem .8rem; border: 1px solid #d9e8e1; border-radius: 99px;
            background: rgba(255,255,255,.82); color: #31574d; font-size: .86rem;
        }
        div[data-testid="stForm"], div[data-testid="stFileUploader"] section {
            border: 1px solid #e0e9e5; border-radius: 18px; background: #fff;
        }
        div[data-testid="stForm"] { padding: 1.15rem 1.35rem; }
        div[data-testid="stFileUploader"] section { padding: 1rem; }
        .stApp label, div[data-testid="stWidgetLabel"] p { color: #35504a !important; }
        div[data-testid="stTextInputRootElement"] {
            background: #fff !important; border: 1px solid #cbd9d3 !important; border-radius: 10px !important;
        }
        div[data-testid="stTextInputRootElement"]:focus-within {
            border-color: #16745f !important; box-shadow: 0 0 0 1px #16745f !important;
        }
        div[data-testid="stTextInput"] input {
            color: #172a27 !important; background: transparent !important; border: 0 !important;
        }
        div[data-testid="stTextInput"] input::placeholder { color: #80908b !important; opacity: 1; }
        div[data-testid="stTextInput"] input:disabled {
            background: #f0f4f2 !important; color: #73827d !important;
            -webkit-text-fill-color: #73827d !important;
        }
        .st-key-page-range input { direction: ltr; text-align: left; }
        div[data-testid="stFileUploader"] button {
            color: #1e5347 !important; background: #eff7f3 !important;
            border: 1px solid #d5e5dd !important; border-radius: 10px !important;
        }
        .stFormSubmitButton button:disabled {
            color: #667872 !important; background: #e7eeeb !important;
            border: 1px solid #d5e0dc !important;
        }
        div[data-testid="stCheckbox"] label { color: #35504a !important; }
        .section-title { color: #1d3831; font-size: 1.25rem; font-weight: 750; margin: 1.8rem 0 .4rem; }
        .helper { color: #667872; font-size: .9rem; line-height: 1.8; margin-bottom: 1rem; }
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
            min-height: 3rem; border-radius: 12px; border: 0;
            background: #16745f; color: white; font-weight: 700;
        }
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
            background: #105b4b; border: 0;
        }
        .stDownloadButton > button { border-radius: 10px; min-height: 2.8rem; }
        [data-testid="stAlert"] { border-radius: 12px; }
        @media (max-width: 640px) {
            .block-container { padding: 1.1rem .85rem 2.5rem; }
            .hero { padding: 1.5rem 1.15rem; border-radius: 18px; }
            .hero p { font-size: .97rem; }
            div[data-testid="stForm"] { padding: .85rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <section class="hero">
          <div class="eyebrow">خواندن دقیق متن چاپی فارسی</div>
          <h1>از صفحهٔ اسکن‌شده تا کتابِ خواندنی</h1>
          <p>کتاب یا تصویر صفحه‌ات را بارگذاری کن؛ متن را استخراج کن و نسخهٔ آمادهٔ مطالعه یا ویرایش را بگیر.</p>
          <div class="feature-row">
            <span class="feature">پردازش محلی</span>
            <span class="feature">مناسب کتاب‌های فارسی</span>
            <span class="feature">خروجی‌های EPUB، Word و PDF</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">۱. فایل‌های ورودی</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="helper">یک یا چند PDF، یا تصویرهای صفحه را انتخاب کن. '
        "مدل‌ها در اولین اجرا دریافت و برای دفعات بعد ذخیره می‌شوند.</div>",
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader(
        "PDF یا تصویر صفحه",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    uploaded_names = [item.name for item in uploads] if uploads else []
    is_pdf = bool(uploaded_names) and all(
        Path(name.replace("\\", "/")).suffix.lower() == ".pdf" for name in uploaded_names
    )
    signature = _uploaded_signature(uploads) if uploads else None
    if st.session_state.get("ketab_ocr_input_signature") != signature:
        st.session_state.pop("ketab_ocr_outputs", None)
        st.session_state.pop("ketab_ocr_page_count", None)
        st.session_state["ketab_ocr_input_signature"] = signature
        st.session_state["book-title"] = Path(uploaded_names[0]).stem if uploaded_names else ""
    safe_names = []
    uploads_valid = False
    if uploads:
        try:
            safe_names = _validate_upload_names(uploaded_names)
            uploads_valid = True
            st.caption(f"{len(uploads)} فایل آمادهٔ پردازش است.")
        except ValueError as error:
            st.error(str(error))

    st.markdown('<div class="section-title">۲. تنظیمات تبدیل</div>', unsafe_allow_html=True)
    with st.form("book-conversion"):
        title = st.text_input("عنوان کتاب", key="book-title")
        page_range = st.text_input(
            "صفحه‌های PDF (اختیاری)",
            placeholder="مثلاً 1-20,25",
            disabled=not is_pdf,
            help="شماره‌ها را با رقم انگلیسی بنویسید؛ خالی گذاشتن یعنی همهٔ صفحه‌ها.",
            key="page-range",
        )
        english = st.checkbox("خواندن نوشته‌های انگلیسی داخل کتاب", value=True)
        submitted = st.form_submit_button(
            "شروع تبدیل",
            type="primary",
            use_container_width=True,
            disabled=not uploads_valid,
        )

    if submitted and uploads_valid:
        st.session_state.pop("ketab_ocr_outputs", None)
        st.session_state.pop("ketab_ocr_page_count", None)
        from ketab_ocr.book import convert
        from ketab_ocr.book.source import parse_page_range

        try:
            selected_pages = parse_page_range(page_range) if page_range.strip() else None
        except ValueError as error:
            st.error(f"تنظیمات ورودی معتبر نیست: {error}")
            return

        with tempfile.TemporaryDirectory(prefix="ketab-ocr-") as temp_dir:
            work = Path(temp_dir)
            input_paths = []
            for item, safe_name in zip(uploads, safe_names):
                path = work / safe_name
                path.write_bytes(item.getvalue())
                input_paths.append(path)

            with st.status("در حال آماده‌سازی مدل OCR…", expanded=True) as status:
                models = cached_models(english)
                status.update(label="در حال خواندن صفحه‌ها و ساخت خروجی‌ها…")

                def progress(index: int, page: Any) -> None:
                    status.write(f"صفحهٔ {index + 1}: {page.name}")

                result = convert(
                    input_paths,
                    work / "output",
                    pages=selected_pages,
                    title=title.strip() or Path(uploaded_names[0]).stem,
                    models=models,
                    progress=progress,
                )
                status.update(label=f"تبدیل {len(result.pages)} صفحه کامل شد.", state="complete")
            output_paths = [result.epub, result.html]
            output_paths.extend(path for path in (result.docx, result.markdown) if path is not None)
            if result.searchable_pdf:
                output_paths.append(result.searchable_pdf)
            st.session_state["ketab_ocr_outputs"] = [
                {
                    "name": path.name,
                    "data": path.read_bytes(),
                    "mime": OUTPUT_MIME_TYPES[path.suffix.lower()],
                }
                for path in output_paths
            ]
            st.session_state["ketab_ocr_page_count"] = len(result.pages)

    outputs = st.session_state.get("ketab_ocr_outputs")
    if outputs:
        st.markdown('<div class="section-title">۳. دریافت فایل‌های آماده</div>', unsafe_allow_html=True)
        st.success(f"{st.session_state['ketab_ocr_page_count']} صفحه با موفقیت پردازش شد.")
        st.markdown(
            '<div class="helper">هر قالب را جداگانه دریافت کن؛ '
            "PDF جست‌وجوپذیر فقط برای صفحه‌های اسکن‌شده ساخته می‌شود.</div>",
            unsafe_allow_html=True,
        )
        columns = st.columns(2)
        for index, output in enumerate(outputs):
            columns[index % len(columns)].download_button(
                label=f"دریافت {output['name']}",
                data=output["data"],
                file_name=output["name"],
                mime=output["mime"],
                use_container_width=True,
                key=f"download-{output['name']}",
            )
    st.caption("Ketab OCR · تشخیص متن چاپی فارسی، با اجرای مدل‌ها روی دستگاه شما")


def launch() -> None:
    try:
        from streamlit.web.cli import main as streamlit_main
    except ImportError as error:
        raise SystemExit("Install the web extra first: pip install 'ketab-ocr[web]'") from error

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    streamlit_main()


if __name__ == "__main__":
    import streamlit as st

    _render_app(st)
