"""Streamlit dashboard for the AI Lost Object Recovery System.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
import platform
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from src.database.db_manager import DatabaseManager
from src.detection.detector import ObjectDetector, resolve_device
from src.matching.embeddings import get_embedder
from src.matching.similarity import similarity_label
from src.results.exporter import DISCLAIMER, results_to_csv, results_to_dataframe, results_to_pdf
from src.results.search_pipeline import SearchPipeline, SearchSettings, delete_result_files
from src.utils.file_handler import (
    ValidationError, save_and_validate_video, validate_image_bytes,
)
from src.utils.helpers import format_timestamp, resolve_stored_path, safe_rmtree

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
config.ensure_directories()

st.set_page_config(page_title="AI Lost Object Recovery", page_icon="🔎", layout="wide")

PAGES = ["Home", "New Search", "Results", "Search History", "System Info"]


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_db() -> DatabaseManager:
    return DatabaseManager()


@st.cache_resource(show_spinner="Loading YOLO model...")
def get_detector(model_name: str) -> ObjectDetector:
    return ObjectDetector(model_name=model_name)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads CLIP weights)...")
def get_cached_embedder(backend: str):
    return get_embedder(backend)


def abs_path(stored: str | None) -> Path | None:
    p = resolve_stored_path(stored, config.BASE_DIR)
    return p if p and p.exists() else None


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home() -> None:
    st.title("🔎 AI Lost Object Recovery System")
    st.caption("Find candidate sightings of a lost object in authorized video footage.")
    db = get_db()
    searches = db.list_searches(1000)
    c1, c2, c3 = st.columns(3)
    c1.metric("Searches run", len(searches))
    best = [s["best_score"] for s in searches if s["best_score"] is not None]
    c2.metric("Best score so far", f"{max(best):.2f}" if best else "-")
    c3.metric("Total matches stored", sum(s["num_results"] for s in searches))

    st.subheader("How it works")
    st.markdown(
        "1. **Upload** a photo of the lost object and one or more *authorized* videos.\n"
        "2. **YOLO** detects objects in sampled frames; a **tracker** groups repeated detections.\n"
        "3. **CLIP** embeds the reference and every crop; **FAISS** ranks crops by cosine similarity.\n"
        "4. Review ranked candidates with timestamp, frame number, bounding box and a clip preview."
    )
    st.warning(
        "**Authorized footage only.** Use this tool only on video you are legally allowed to "
        "review. People in preview frames and clips are blurred by default, uploads are deleted "
        "after each search, and nothing leaves this machine."
    )
    st.info(DISCLAIMER)
    if searches:
        st.subheader("Recent searches")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Search": s["search_id"], "Date": s["created_at"],
                        "References": ", ".join(s["reference_images"]),
                        "Videos": ", ".join(s["video_files"]),
                        "Best score": s["best_score"], "Matches": s["num_results"],
                    }
                    for s in searches[:5]
                ]
            ),
            use_container_width=True, hide_index=True,
        )


def page_new_search() -> None:
    st.title("New Search")
    db = get_db()

    st.subheader("1. Lost object image(s)")
    ref_files = st.file_uploader(
        f"Upload up to {config.MAX_REFERENCE_IMAGES} reference image(s) "
        f"({', '.join(config.ALLOWED_IMAGE_EXTENSIONS)}, max {config.MAX_IMAGE_SIZE_MB} MB each)",
        type=[e.lstrip(".") for e in config.ALLOWED_IMAGE_EXTENSIONS],
        accept_multiple_files=True,
    )
    references = []
    if ref_files:
        cols = st.columns(min(len(ref_files), 5))
        for i, f in enumerate(ref_files[: config.MAX_REFERENCE_IMAGES]):
            try:
                img = validate_image_bytes(f.getvalue(), f.name)
                references.append((f.name, img))
                cols[i % len(cols)].image(img, caption=f.name, use_container_width=True)
            except ValidationError as exc:
                st.error(f"{f.name}: {exc}")
        if len(ref_files) > config.MAX_REFERENCE_IMAGES:
            st.warning(f"Only the first {config.MAX_REFERENCE_IMAGES} images are used.")

    st.subheader("2. Authorized video(s)")
    vid_files = st.file_uploader(
        f"Upload up to {config.MAX_VIDEOS} video(s) "
        f"({', '.join(config.ALLOWED_VIDEO_EXTENSIONS)}, max {config.MAX_VIDEO_SIZE_MB} MB each)",
        type=[e.lstrip(".") for e in config.ALLOWED_VIDEO_EXTENSIONS],
        accept_multiple_files=True,
    )

    st.subheader("3. Settings")
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Object category", list(config.CATEGORY_PRESETS), index=0)
    sample_fps = c2.slider("Frames analysed per second", 0.5, 10.0, config.DEFAULT_SAMPLE_FPS, 0.5,
                           help="Lower = faster, but short appearances may be missed.")
    top_k = c3.slider("Max results per reference", 1, 50, config.DEFAULT_TOP_K)
    c4, c5, c6 = st.columns(3)
    sim_thr = c4.slider("Similarity threshold", 0.0, 1.0, config.DEFAULT_SIMILARITY_THRESHOLD, 0.01)
    det_conf = c5.slider("Detection confidence", 0.05, 0.95, config.DETECTION_CONFIDENCE, 0.05)
    backend = c6.selectbox("Embedding model", ["clip", "histogram"],
                           index=0 if config.EMBEDDING_BACKEND == "clip" else 1,
                           help="'histogram' is a weak offline fallback that needs no download.")
    with st.expander("Advanced"):
        tracker = st.selectbox("Tracker", ["iou", "bytetrack"],
                               index=0 if config.TRACKER_BACKEND == "iou" else 1,
                               help="ByteTrack works best with a high sampling rate (>= 10 fps).")
        make_clips = st.checkbox("Generate preview clips", True)
        blur = st.checkbox("Blur people in previews and clips", config.BLUR_PEOPLE_DEFAULT)
        delete_uploads = st.checkbox("Delete uploaded videos after search",
                                     config.DELETE_UPLOADS_AFTER_SEARCH)
    st.caption("Similarity scores are not probabilities - always verify matches manually.")

    authorized = st.checkbox("I confirm I am authorized to analyse these videos.")
    ready = bool(references) and bool(vid_files) and authorized
    if st.button("🚀 Start search", type="primary", disabled=not ready):
        run_search(
            db, references, vid_files[: config.MAX_VIDEOS],
            SearchSettings(
                similarity_threshold=sim_thr, top_k=top_k, sample_fps=sample_fps,
                detection_confidence=det_conf, categories=config.CATEGORY_PRESETS[category],
                tracker=tracker, make_clips=make_clips, blur_people=blur,
            ),
            backend, delete_uploads,
        )


def run_search(db, references, vid_files, settings, backend, delete_uploads) -> None:
    session_dir = config.UPLOAD_DIR / "session"
    saved: list[tuple[str, Path]] = []
    try:
        for f in vid_files:
            try:
                path, info = save_and_validate_video(f.getvalue(), f.name, session_dir)
                saved.append((f.name, path))
                st.write(f"✔ {f.name}: {info.width}x{info.height}, {info.fps:.1f} fps, "
                         f"{info.duration_seconds:.1f}s")
            except ValidationError as exc:
                st.error(f"{f.name}: {exc}")
        if not saved:
            st.error("No valid videos to analyse.")
            return

        bar = st.progress(0.0, text="Starting...")
        try:
            pipeline = SearchPipeline(
                get_detector(config.YOLO_MODEL_NAME), get_cached_embedder(backend), db
            )
            outcome = pipeline.run(
                references, saved, settings,
                progress=lambda frac, msg: bar.progress(frac, text=msg),
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Search failed")
            st.error(f"Search failed: {exc}")
            return
        st.session_state["current_search"] = outcome.search_id
        st.success(f"Search finished: {len(outcome.results)} candidate match(es).")
        st.info("Open the **Results** page from the sidebar to review them.")
    finally:
        if delete_uploads:
            safe_rmtree(session_dir)


def render_result_card(r: dict[str, Any]) -> None:
    c1, c2, c3 = st.columns([1, 2, 2])
    crop = abs_path(r.get("crop_path"))
    frame = abs_path(r.get("frame_path"))
    if crop:
        c1.image(str(crop), caption="Detected object", use_container_width=True)
    if frame:
        c2.image(str(frame), caption="Frame with bounding box", use_container_width=True)
    c3.markdown(
        f"**#{r['rank']} - {similarity_label(r['similarity'])}**  \n"
        f"Similarity: `{r['similarity']:.3f}`  \n"
        f"Reference: `{r['reference_image']}`  \n"
        f"Video: `{r['video_name']}`  \n"
        f"Timestamp: `{format_timestamp(r['timestamp_sec'])}`  \n"
        f"Frame: `{r['frame_number']}`  \n"
        f"Bounding box: `{tuple(r['bbox'])}`  \n"
        f"Class: `{r.get('class_name')}`"
        + (f" - track `{r['track_id']}`" if r.get("track_id") is not None else "")
    )
    clip = abs_path(r.get("clip_path"))
    if clip:
        with c3.expander("▶ Preview clip"):
            st.video(str(clip))


def page_results() -> None:
    st.title("Search Results")
    db = get_db()
    searches = db.list_searches(200)
    if not searches:
        st.info("No searches yet. Start one on the **New Search** page.")
        return
    ids = [s["search_id"] for s in searches]
    default = ids.index(st.session_state["current_search"]) if st.session_state.get(
        "current_search") in ids else 0
    sid = st.selectbox(
        "Search", ids, index=default,
        format_func=lambda i: next(
            f"{s['created_at']} - {', '.join(s['reference_images'])} ({s['num_results']} matches)"
            for s in searches if s["search_id"] == i
        ),
    )
    search = db.get_search(sid)
    results = db.get_results(sid)
    st.caption(DISCLAIMER)

    stats = search["stats"]
    if stats:
        with st.expander("Detection & matching statistics", expanded=True):
            m = st.columns(5)
            m[0].metric("Frames analysed", stats.get("frames_analyzed", 0))
            m[1].metric("Detections", stats.get("detections_total", 0))
            m[2].metric("Crops embedded", stats.get("candidates_embedded", 0))
            m[3].metric("Unique tracks", stats.get("unique_tracks", 0))
            m[4].metric("Matches", stats.get("matches", 0))
            if stats.get("class_counts"):
                st.bar_chart(pd.Series(stats["class_counts"], name="detections"))

    if not results:
        st.warning("No matches above the threshold. Try lowering the similarity threshold, "
                   "raising the sampling rate or choosing 'All objects'.")
        return

    lo = min(r["similarity"] for r in results)
    thr = st.slider("Display threshold", 0.0, 1.0, float(max(lo, search["settings"].get(
        "similarity_threshold", 0.0))), 0.01,
        help="Hide matches below this score (applies to stored results).")
    shown = [r for r in results if r["similarity"] >= thr]
    st.write(f"Showing **{len(shown)}** of {len(results)} stored matches.")

    d1, d2, _ = st.columns([1, 1, 4])
    d1.download_button("⬇ CSV", results_to_csv(shown), f"results_{sid}.csv", "text/csv")
    d2.download_button("⬇ PDF", results_to_pdf(shown, search, config.BASE_DIR),
                       f"results_{sid}.pdf", "application/pdf")
    st.dataframe(results_to_dataframe(shown), use_container_width=True, hide_index=True)
    st.divider()
    for r in shown:
        render_result_card(r)
        st.divider()


def page_history() -> None:
    st.title("Search History")
    db = get_db()
    searches = db.list_searches(500)
    if not searches:
        st.info("History is empty.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Search ID": s["search_id"], "Date": s["created_at"],
                    "Reference images": ", ".join(s["reference_images"]),
                    "Videos": ", ".join(s["video_files"]),
                    "Best score": s["best_score"], "Matches": s["num_results"],
                    "Status": s["status"],
                }
                for s in searches
            ]
        ),
        use_container_width=True, hide_index=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        sid = st.selectbox("Delete one search", [s["search_id"] for s in searches])
        if st.button("🗑 Delete selected search"):
            delete_search_everywhere(db, sid)
            st.rerun()
    with c2:
        st.write("Delete **all** history and generated files (crops, frames, clips, exports).")
        confirm = st.checkbox("Yes, delete everything")
        if st.button("🗑 Delete all history", disabled=not confirm):
            delete_result_files(db.delete_all())
            for d in (config.CROPS_DIR, config.FRAMES_DIR, config.CLIPS_DIR, config.EXPORTS_DIR):
                for child in d.iterdir():
                    if child.name != ".gitkeep":
                        safe_rmtree(child) if child.is_dir() else child.unlink(missing_ok=True)
            st.session_state.pop("current_search", None)
            st.rerun()


def delete_search_everywhere(db: DatabaseManager, search_id: str) -> None:
    delete_result_files(db.delete_search(search_id))
    for root in (config.CROPS_DIR, config.FRAMES_DIR, config.CLIPS_DIR):
        safe_rmtree(root / search_id)


def page_system() -> None:
    st.title("System Information")
    import torch
    import ultralytics

    info = {
        "Python": platform.python_version(),
        "Platform": platform.platform(),
        "PyTorch": torch.__version__,
        "Ultralytics": ultralytics.__version__,
        "Compute device": resolve_device(config.DEVICE),
        "YOLO model": config.YOLO_MODEL_NAME,
        "Embedding backend": config.EMBEDDING_BACKEND,
        "CLIP model": f"{config.CLIP_MODEL_NAME} / {config.CLIP_PRETRAINED}",
        "FFmpeg (H.264 clips)": "found" if shutil.which("ffmpeg") else "not found (clips use mp4v)",
        "Database": str(config.DB_PATH.relative_to(config.BASE_DIR)
                        if config.DB_PATH.is_relative_to(config.BASE_DIR) else config.DB_PATH),
    }
    st.table(pd.Series(info, name="Value"))
    st.subheader("Limitations")
    st.markdown(
        "- Similarity measures *visual resemblance*, not identity. Two phones of the same model look alike.\n"
        "- Lighting, camera angle, occlusion, motion blur and low resolution all reduce accuracy.\n"
        "- YOLO's COCO classes do not include wallets or keys; use **All objects** for those, "
        "but detection of small items is unreliable.\n"
        "- Sparse frame sampling can miss short appearances.\n"
        "- Treat every result as a lead to verify by a human, never as proof."
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    with st.sidebar:
        st.header("🔎 Lost Object Recovery")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.caption("Authorized footage only. Uploads are processed locally.")
    {
        "Home": page_home, "New Search": page_new_search, "Results": page_results,
        "Search History": page_history, "System Info": page_system,
    }[page]()


main()
