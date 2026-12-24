# """
# app.py
# Smart Waste Classification — Streamlit Web Application

# Pages:
#   🏠 Home
#   🔍 Classify Image
#   📷 Webcam
#   📊 Model Evaluation
#   📜 Prediction History
#   ℹ️  About

# Run with:
#   streamlit run app.py
# """

# from __future__ import annotations

# import json
# import os
# import sys
# import traceback
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# # ── Project root on path ─────────────────────────────────────
# _ROOT = Path(__file__).resolve().parent
# if str(_ROOT) not in sys.path:
#     sys.path.insert(0, str(_ROOT))

# os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# import streamlit as st

# # ─────────────────────────────────────────────────────────────
# # Page configuration — must be first Streamlit call
# # ─────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="Smart Waste Classifier",
#     page_icon="♻️",
#     layout="wide",
#     initial_sidebar_state="expanded",
#     menu_items={
#         "Get Help": "https://github.com",
#         "About": "Smart Waste Classification — B.Tech CSE Computer Vision Mini Project",
#     },
# )

# # ─────────────────────────────────────────────────────────────
# # Custom CSS — sustainability-themed, clean academic UI
# # ─────────────────────────────────────────────────────────────
# st.markdown(
#     """
#     <style>
#     /* ── Global ── */
#     :root {
#         --text-color: #1f2933;
#         --secondary-text-color: #4b5563;
#     }
#     [data-testid="stAppViewContainer"] {
#         background: #f8fffe;
#         color: #1f2933;
#     }
#     [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
#         color: #1f2933;
#     }
#     [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
#         color: #4b5563;
#     }
#     [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] {
#         color: #1f2933;
#     }
#     [data-testid="stAlert"],
#     [data-testid="stAlert"] * {
#         color: #1f2933 !important;
#     }
#     [data-testid="stAppViewContainer"] input,
#     [data-testid="stAppViewContainer"] textarea {
#         color: #1f2933;
#     }
#     [data-testid="stAppViewContainer"] input::placeholder,
#     [data-testid="stAppViewContainer"] textarea::placeholder {
#         color: #5f6b66;
#     }
#     [data-testid="stSidebar"] {
#         background: linear-gradient(180deg, #1a4731 0%, #2d7a4f 100%);
#     }
#     [data-testid="stSidebar"] * {
#         color: #e8f5e9 !important;
#     }
#     [data-testid="stSidebar"] .stRadio label {
#         font-size: 1rem;
#         padding: 6px 0;
#     }

#     /* ── Headers ── */
#     h1 { color: #1a4731; font-weight: 800; }
#     h2 { color: #1f5f3d; font-weight: 700; }
#     h3 { color: #1f5f3d; font-weight: 600; }

#     /* ── Metric cards ── */
#     .metric-card {
#         background: white;
#         border-radius: 12px;
#         padding: 18px 20px;
#         box-shadow: 0 2px 8px rgba(0,0,0,0.08);
#         border-left: 4px solid #2d7a4f;
#         margin-bottom: 12px;
#     }
#     .metric-value {
#         font-size: 2rem;
#         font-weight: 800;
#         color: #1a4731;
#     }
#     .metric-label {
#         font-size: 0.85rem;
#         color: #4b5563;
#         text-transform: uppercase;
#         letter-spacing: 0.05em;
#     }

#     /* ── Prediction result box ── */
#     .prediction-box {
#         background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
#         border: 2px solid #2d7a4f;
#         border-radius: 16px;
#         padding: 24px;
#         text-align: center;
#         margin: 16px 0;
#     }
#     .prediction-class {
#         font-size: 2.5rem;
#         font-weight: 800;
#         color: #1a4731;
#         text-transform: uppercase;
#         letter-spacing: 0.1em;
#     }
#     .confidence-badge {
#         display: inline-block;
#         padding: 6px 20px;
#         border-radius: 20px;
#         font-size: 1.1rem;
#         font-weight: 700;
#         margin-top: 8px;
#     }

#     /* ── Info badges ── */
#     .status-ok {
#         background: #e8f5e9; color: #2d7a4f;
#         padding: 4px 12px; border-radius: 12px;
#         font-size: 0.85rem; font-weight: 600;
#     }
#     .status-warn {
#         background: #fff8e1; color: #8a5a00;
#         padding: 4px 12px; border-radius: 12px;
#         font-size: 0.85rem; font-weight: 600;
#     }
#     .status-error {
#         background: #ffebee; color: #c62828;
#         padding: 4px 12px; border-radius: 12px;
#         font-size: 0.85rem; font-weight: 600;
#     }

#     /* ── Category icons ── */
#     .category-grid {
#         display: flex; flex-wrap: wrap; gap: 12px;
#     }
#     .category-card {
#         background: white;
#         border-radius: 12px;
#         padding: 16px;
#         flex: 1 1 140px;
#         text-align: center;
#         box-shadow: 0 2px 6px rgba(0,0,0,0.07);
#         border: 1px solid #e0e0e0;
#     }
#     .category-icon { font-size: 2rem; }
#     .category-name { font-weight: 700; margin-top: 6px; font-size: 0.9rem; color: #333; }

#     /* ── Divider ── */
#     .section-divider {
#         border: none; border-top: 2px solid #e0e0e0;
#         margin: 24px 0;
#     }

#     /* ── Scrollable history table ── */
#     .history-table {
#         max-height: 400px; overflow-y: auto;
#         border-radius: 8px;
#     }

#     /* ── Hide Streamlit branding ── */
#     footer { visibility: hidden; }
#     </style>
#     """,
#     unsafe_allow_html=True,
# )

# # ─────────────────────────────────────────────────────────────
# # Lazy imports
# # ─────────────────────────────────────────────────────────────

# @st.cache_resource(show_spinner="Loading model …")
# def _load_model_cached():
#     """Load and cache the Keras model. Returns (model, error_message)."""
#     try:
#         from src.model import load_model
#         model = load_model()
#         return model, None
#     except FileNotFoundError as exc:
#         return None, str(exc)
#     except Exception as exc:
#         return None, f"Unexpected error loading model: {exc}\n{traceback.format_exc()}"


# @st.cache_data(show_spinner=False)
# def _load_class_names_cached():
#     try:
#         from src.utils import load_class_names
#         return load_class_names(), None
#     except FileNotFoundError as exc:
#         return None, str(exc)


# @st.cache_data(show_spinner=False)
# def _load_recycling_guidance():
#     try:
#         from src.utils import load_recycling_guidance
#         return load_recycling_guidance(), None
#     except Exception as exc:
#         return None, str(exc)


# @st.cache_data(show_spinner=False)
# def _load_eval_summary():
#     """Load evaluation summary JSON if it exists."""
#     try:
#         from src.utils import get_project_root
#         root = get_project_root()
#         path = root / "outputs" / "evaluation" / "evaluation_summary.json"
#         if not path.exists():
#             return None, None
#         with open(path, "r", encoding="utf-8") as fh:
#             return json.load(fh), None
#     except Exception as exc:
#         return None, str(exc)


# @st.cache_data(show_spinner=False)
# def _load_training_history():
#     """Load training history JSON if it exists."""
#     try:
#         from src.utils import load_history
#         return load_history(), None
#     except Exception as exc:
#         return None, str(exc)


# # ─────────────────────────────────────────────────────────────
# # Session state
# # ─────────────────────────────────────────────────────────────

# def _init_session_state():
#     if "prediction_history" not in st.session_state:
#         st.session_state.prediction_history = []
#     if "current_page" not in st.session_state:
#         st.session_state.current_page = "🏠 Home"


# _init_session_state()


# def _add_to_history(class_name: str, confidence: float, top_alt: str):
#     st.session_state.prediction_history.append({
#         "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "class": class_name,
#         "confidence": f"{confidence*100:.1f}%",
#         "top_alternative": top_alt,
#     })


# # ─────────────────────────────────────────────────────────────
# # Sidebar navigation
# # ─────────────────────────────────────────────────────────────

# with st.sidebar:
#     st.markdown(
#         """
#         <div style='text-align:center; padding: 12px 0 20px;'>
#           <div style='font-size:3rem;'>♻️</div>
#           <div style='font-size:1.1rem; font-weight:800; color:#a5d6a7;'>Smart Waste</div>
#           <div style='font-size:0.75rem; color:#c8e6c9; letter-spacing:0.08em;'>CLASSIFIER</div>
#         </div>
#         """,
#         unsafe_allow_html=True,
#     )

#     page = st.radio(
#         "Navigation",
#         options=[
#             "🏠 Home",
#             "🔍 Classify Image",
#             "📷 Webcam",
#             "📊 Model Evaluation",
#             "📜 Prediction History",
#             "ℹ️ About",
#         ],
#         label_visibility="collapsed",
#     )

#     st.markdown("---")
#     st.markdown(
#         """
#         <div style='font-size:0.72rem; color:#a5d6a7; padding: 8px 0;'>
#         <b>B.Tech CSE — Computer Vision</b><br>
#         MobileNetV2 · Transfer Learning<br>
#         6 Waste Categories<br><br>
#         Dataset: Kaggle Garbage Classification
#         </div>
#         """,
#         unsafe_allow_html=True,
#     )

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: HOME ───────────────────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# if page == "🏠 Home":
#     # Hero
#     col_title, col_logo = st.columns([4, 1])
#     with col_title:
#         st.markdown("# ♻️ Smart Waste Classification")
#         st.markdown(
#             "**AI-powered waste identification using MobileNetV2 Transfer Learning**  \n"
#             "Upload a photo of any waste item and get instant classification with recycling guidance."
#         )
#     with col_logo:
#         st.markdown("<div style='font-size:5rem;text-align:center;'>🌍</div>", unsafe_allow_html=True)

#     st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

#     # System status
#     st.markdown("### 🔧 System Status")

#     model, model_err = _load_model_cached()
#     class_names, cn_err = _load_class_names_cached()
#     eval_summary, _ = _load_eval_summary()

#     s_col1, s_col2, s_col3 = st.columns(3)

#     with s_col1:
#         if model is not None:
#             st.success("✅ **Model**: Loaded & ready")
#         else:
#             st.warning("⚠️ **Model**: Not trained yet")

#     with s_col2:
#         if class_names is not None:
#             st.success(f"✅ **Classes**: {len(class_names)} classes mapped")
#         else:
#             st.warning("⚠️ **Classes**: Run training first")

#     with s_col3:
#         if eval_summary is not None:
#             acc = eval_summary.get("test_accuracy", 0)
#             st.success(f"✅ **Evaluation**: {acc:.1%} test accuracy")
#         else:
#             st.info("ℹ️ **Evaluation**: Not yet run")

#     if model is None:
#         st.markdown("---")
#         st.info(
#             "**📋 Getting Started**\n\n"
#             "The model hasn't been trained yet. Follow these steps:\n\n"
#             "1. **Download the dataset** from [Kaggle Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)\n"
#             "2. **Extract** it to `data/garbage/` in the project folder\n"
#             "3. **Inspect** the dataset: `python scripts/inspect_dataset.py`\n"
#             "4. **Train** the model: `python -m src.train`\n"
#             "5. **Evaluate**: `python -m src.evaluate`\n"
#             "6. **Restart** this Streamlit app\n\n"
#             "See `README.md` for full instructions."
#         )

#     st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

#     # Waste categories
#     st.markdown("### 🗂️ Supported Waste Categories")

#     guidance, _ = _load_recycling_guidance()
#     categories = [
#         ("cardboard", "📦", "#E67E22"),
#         ("glass", "🍾", "#3498DB"),
#         ("metal", "🥫", "#95A5A6"),
#         ("paper", "📄", "#F39C12"),
#         ("plastic", "🧴", "#2ECC71"),
#         ("trash", "🗑️", "#7F8C8D"),
#     ]

#     cat_cols = st.columns(6)
#     for i, (cat, icon, color) in enumerate(categories):
#         with cat_cols[i]:
#             disposal = ""
#             if guidance and cat in guidance:
#                 disposal = guidance[cat].get("disposal", "")
#             st.markdown(
#                 f"""
#                 <div class="category-card" style="border-top: 4px solid {color};">
#                   <div class="category-icon">{icon}</div>
#                   <div class="category-name">{cat.capitalize()}</div>
#                   <div style="font-size:0.72rem; color:#4b5563; margin-top:4px;">{disposal}</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True,
#             )

#     st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

#     # How it works
#     st.markdown("### ⚙️ How It Works")
#     hw_cols = st.columns(4)
#     steps = [
#         ("📤", "Upload", "Upload a JPG/PNG photo of a waste item"),
#         ("🔬", "Preprocess", "Image resized to 224×224 px, MobileNetV2 normalisation applied"),
#         ("🧠", "Classify", "Deep learning model runs inference across 6 waste classes"),
#         ("♻️", "Guide", "Top prediction shown with confidence and recycling guidance"),
#     ]
#     for col, (icon, title, desc) in zip(hw_cols, steps):
#         with col:
#             st.markdown(
#                 f"""
#                 <div class="metric-card" style="text-align:center;">
#                   <div style="font-size:2.2rem;">{icon}</div>
#                   <div style="font-weight:700; margin-top:8px; color:#1a4731;">{title}</div>
#                   <div style="font-size:0.82rem; color:#555; margin-top:4px;">{desc}</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True,
#             )

#     # CTA
#     st.markdown("---")
#     st.markdown(
#         """
#         <div style="text-align:center; padding: 20px;">
#           <div style="font-size:1.3rem; font-weight:700; color:#1a4731;">
#             Ready to classify? Select <b>🔍 Classify Image</b> from the sidebar!
#           </div>
#         </div>
#         """,
#         unsafe_allow_html=True,
#     )

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: CLASSIFY IMAGE ─────────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# elif page == "🔍 Classify Image":
#     st.markdown("# 🔍 Classify Waste Image")
#     st.markdown("Upload an image of a waste item to classify it and receive recycling guidance.")

#     model, model_err = _load_model_cached()
#     class_names, cn_err = _load_class_names_cached()
#     guidance, _ = _load_recycling_guidance()

#     if model is None:
#         st.error(
#             f"⚠️ **Model not available**\n\n{model_err}\n\n"
#             "Please train the model first. See the **Home** page for instructions."
#         )
#         st.stop()

#     if class_names is None:
#         st.error(
#             f"⚠️ **Class names not found**\n\n{cn_err}\n\n"
#             "Re-run training to regenerate `models/class_names.json`."
#         )
#         st.stop()

#     # File uploader
#     uploaded_file = st.file_uploader(
#         "Upload a waste image",
#         type=["jpg", "jpeg", "png", "bmp"],
#         help="Supported formats: JPG, JPEG, PNG, BMP. Max 200 MB.",
#     )

#     if uploaded_file is not None:
#         col_img, col_result = st.columns([1, 1], gap="large")

#         with col_img:
#             st.markdown("#### 🖼️ Uploaded Image")
#             try:
#                 from PIL import Image
#                 img_pil = Image.open(uploaded_file).convert("RGB")
#                 st.image(img_pil, use_column_width=True, caption=uploaded_file.name)
#                 w, h = img_pil.size
#                 st.caption(f"Dimensions: {w} × {h} px  |  Size: {uploaded_file.size // 1024} KB")
#             except Exception as exc:
#                 st.error(f"❌ Could not open image: {exc}")
#                 st.stop()

#         with col_result:
#             st.markdown("#### 🧠 Prediction")

#             if st.button("🔍 Classify", type="primary", use_container_width=True):
#                 with st.spinner("Running inference …"):
#                     try:
#                         import numpy as np
#                         from src.predict import predict_single

#                         result = predict_single(
#                             image_input=img_pil,
#                             model=model,
#                             class_names=class_names,
#                         )

#                         if not result.is_valid:
#                             st.error(f"❌ Prediction failed: {result.error}")
#                         else:
#                             # ── Top prediction ───────────────
#                             conf_pct = result.confidence * 100
#                             color = result.confidence_color
#                             st.markdown(
#                                 f"""
#                                 <div class="prediction-box">
#                                   <div class="prediction-class">{result.predicted_class}</div>
#                                   <div class="confidence-badge"
#                                        style="background:{color}22; color:{color}; border:2px solid {color};">
#                                     {conf_pct:.1f}% — {result.confidence_label}
#                                   </div>
#                                 </div>
#                                 """,
#                                 unsafe_allow_html=True,
#                             )

#                             # ── Top 3 ───────────────────────
#                             st.markdown("**Top 3 Predictions**")
#                             for cls, prob in result.top_predictions(3):
#                                 bar_pct = int(prob * 100)
#                                 st.markdown(
#                                     f"""
#                                     <div style="margin: 4px 0;">
#                                       <div style="display:flex; justify-content:space-between; font-size:0.88rem;">
#                                         <span style="font-weight:600;">{cls.capitalize()}</span>
#                                         <span>{prob*100:.1f}%</span>
#                                       </div>
#                                       <div style="background:#e0e0e0; border-radius:4px; height:8px; margin-top:2px;">
#                                         <div style="background:#2d7a4f; width:{bar_pct}%;
#                                                     height:8px; border-radius:4px;"></div>
#                                       </div>
#                                     </div>
#                                     """,
#                                     unsafe_allow_html=True,
#                                 )

#                             # ── Add to history ───────────────
#                             top_alt = result.top_predictions(2)[1][0] if len(result.top_predictions(2)) > 1 else "—"
#                             _add_to_history(result.predicted_class, result.confidence, top_alt)

#                     except Exception as exc:
#                         st.error(f"❌ Unexpected error: {exc}")
#                         with st.expander("Stack trace"):
#                             st.code(traceback.format_exc())

#         # ── Recycling guidance ───────────────────────────────
#         if guidance and "result" in dir() and hasattr(result, "predicted_class") and result.is_valid:
#             cls_guidance = guidance.get(result.predicted_class, {})
#             if cls_guidance:
#                 st.markdown("---")
#                 st.markdown(f"### {cls_guidance.get('icon', '♻️')} Recycling Guidance — {result.predicted_class.capitalize()}")

#                 g_col1, g_col2 = st.columns(2)
#                 with g_col1:
#                     st.markdown(f"**Disposal method:** {cls_guidance.get('disposal', 'N/A')}")
#                     st.markdown(f"**Bin colour:** {cls_guidance.get('bin_color', 'N/A')}")
#                     st.markdown("**Tips:**")
#                     for tip in cls_guidance.get("tips", []):
#                         st.markdown(f"- {tip}")

#                 with g_col2:
#                     st.markdown("**Not accepted:**")
#                     for item in cls_guidance.get("not_accepted", []):
#                         st.markdown(f"- ❌ {item}")
#                     impact = cls_guidance.get("environmental_impact", "")
#                     if impact:
#                         st.info(f"🌱 **Environmental Impact:** {impact}")

#                 st.caption(f"⚠️ {cls_guidance.get('disclaimer', '')}")

#     else:
#         # Empty state
#         st.markdown(
#             """
#             <div style="text-align:center; padding: 60px 20px; color:#4b5563;">
#               <div style="font-size:4rem;">📁</div>
#               <div style="font-size:1.1rem; margin-top:12px;">Upload a waste image to get started</div>
#               <div style="font-size:0.85rem; margin-top:6px;">
#                 Supported: JPG · JPEG · PNG · BMP
#               </div>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: WEBCAM ─────────────────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# elif page == "📷 Webcam":
#     st.markdown("# 📷 Webcam Classification")
#     st.markdown("Capture an image using your webcam and classify it instantly.")

#     model, model_err = _load_model_cached()
#     class_names, cn_err = _load_class_names_cached()
#     guidance, _ = _load_recycling_guidance()

#     if model is None:
#         st.error("⚠️ Model not available. Please train the model first.")
#         st.stop()

#     st.info(
#         "ℹ️ **Note:** This feature uses Streamlit's built-in camera input (`st.camera_input`), "
#         "which works in any browser without additional setup."
#     )

#     cam_image = st.camera_input("Point camera at a waste item and click 📸")

#     if cam_image is not None:
#         col_cam, col_cam_result = st.columns([1, 1], gap="large")

#         with col_cam:
#             st.markdown("#### 📷 Captured Frame")
#             from PIL import Image as PILImage
#             img_pil = PILImage.open(cam_image).convert("RGB")
#             st.image(img_pil, use_column_width=True)

#         with col_cam_result:
#             st.markdown("#### 🧠 Classification Result")
#             with st.spinner("Classifying …"):
#                 try:
#                     from src.predict import predict_single
#                     result = predict_single(
#                         image_input=img_pil,
#                         model=model,
#                         class_names=class_names,
#                     )

#                     if not result.is_valid:
#                         st.error(f"❌ {result.error}")
#                     else:
#                         conf_pct = result.confidence * 100
#                         color = result.confidence_color
#                         st.markdown(
#                             f"""
#                             <div class="prediction-box">
#                               <div class="prediction-class">{result.predicted_class}</div>
#                               <div class="confidence-badge"
#                                    style="background:{color}22; color:{color}; border:2px solid {color};">
#                                 {conf_pct:.1f}% — {result.confidence_label}
#                               </div>
#                             </div>
#                             """,
#                             unsafe_allow_html=True,
#                         )

#                         st.markdown("**Top 3 Predictions**")
#                         for cls, prob in result.top_predictions(3):
#                             bar_pct = int(prob * 100)
#                             st.markdown(
#                                 f"""
#                                 <div style="margin: 4px 0;">
#                                   <div style="display:flex; justify-content:space-between; font-size:0.88rem;">
#                                     <span style="font-weight:600;">{cls.capitalize()}</span>
#                                     <span>{prob*100:.1f}%</span>
#                                   </div>
#                                   <div style="background:#e0e0e0; border-radius:4px; height:8px; margin-top:2px;">
#                                     <div style="background:#2d7a4f; width:{bar_pct}%;
#                                                 height:8px; border-radius:4px;"></div>
#                                   </div>
#                                 </div>
#                                 """,
#                                 unsafe_allow_html=True,
#                             )

#                         # Recycling guidance snippet
#                         if guidance:
#                             cls_g = guidance.get(result.predicted_class, {})
#                             if cls_g:
#                                 st.markdown("---")
#                                 st.markdown(
#                                     f"**{cls_g.get('icon','♻️')} {cls_g.get('disposal','Disposal')}** · "
#                                     f"{cls_g.get('bin_color','')}"
#                                 )
#                                 for tip in cls_g.get("tips", [])[:2]:
#                                     st.markdown(f"- {tip}")

#                         _add_to_history(
#                             result.predicted_class, result.confidence,
#                             result.top_predictions(2)[1][0] if len(result.top_predictions(2)) > 1 else "—"
#                         )

#                 except Exception as exc:
#                     st.error(f"❌ Classification error: {exc}")

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: MODEL EVALUATION ───────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# elif page == "📊 Model Evaluation":
#     st.markdown("# 📊 Model Evaluation Dashboard")
#     st.markdown("Real evaluation results computed on the held-out test set.")

#     eval_summary, eval_err = _load_eval_summary()
#     history, hist_err = _load_training_history()

#     # if eval_summary is None:
#     #     st.warning(
#     #         "⚠️ **Evaluation results not found.**\n\n"
#     #         "Run the evaluation script after training:\n"
#     #         "```\npython -m src.evaluate\n```"
#     #     )
#     # else:
#     #     # ── Summary metrics ─────────────────────────────────
#     #     st.markdown("### 🎯 Test Set Performance")
#     #     m1, m2, m3, m4, m5 = st.columns(5)
   
# if eval_summary is None:
#     st.error("Evaluation summary could not be loaded.")

#     st.write("Error:", eval_err or "No error returned. File may be missing.")

#     from src.utils import get_project_root

#     root = get_project_root()
#     path = root / "outputs" / "evaluation" / "evaluation_summary.json"

#     st.write("Project root:", str(root))
#     st.write("Evaluation file:", str(path))
#     st.write("File exists:", path.exists())

#     if path.exists():
#         st.write("File size:", path.stat().st_size, "bytes")

# else:
#     # Summary metrics
#     st.markdown("### 🎯 Test Set Performance")
#     m1, m2, m3, m4, m5 = st.columns(5)

#     def _metric_card(col, label, value, suffix=""):
#         with col:
#             st.markdown(
#                 f"""
#                 <div class="metric-card">
#                     <div class="metric-value">{value}{suffix}</div>
#                     <div class="metric-label">{label}</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True,
#             )

#     _metric_card(m1, "Test Accuracy", f"{eval_summary.get('test_accuracy', 0):.1%}")
#     _metric_card(m2, "Macro F1", f"{eval_summary.get('macro_f1', 0):.3f}")
#     _metric_card(m3, "Weighted F1", f"{eval_summary.get('weighted_f1', 0):.3f}")
#     _metric_card(m4, "Macro Precision", f"{eval_summary.get('macro_precision', 0):.3f}")
#     _metric_card(m5, "Test Samples", str(eval_summary.get("num_test_samples", "—")))

#     st.markdown("---")

#     # Per-class table
#     st.markdown("### 📋 Per-Class Metrics")
#     per_class = eval_summary.get("per_class_metrics", {})

#     if per_class:
#         import pandas as pd

#         rows = []
#         for cls, metrics in per_class.items():
#             rows.append({
#                 "Class": cls.capitalize(),
#                 "Precision": f"{metrics['precision']:.3f}",
#                 "Recall": f"{metrics['recall']:.3f}",
#                 "F1-Score": f"{metrics['f1_score']:.3f}",
#                 "Support": metrics["support"],
#             })

#         df = pd.DataFrame(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)

#     st.markdown("---")


#         # ── Confusion matrix ─────────────────────────────────
#         st.markdown("### 🔢 Confusion Matrix")
#         from src.utils import get_project_root
#         root = get_project_root()
#         cm_path = root / "outputs" / "evaluation" / "confusion_matrix_normalised.png"
#         if cm_path.exists():
#             st.image(str(cm_path), caption="Normalised Confusion Matrix", use_column_width=True)
#         else:
#             cm_data = eval_summary.get("confusion_matrix")
#             if cm_data:
#                 import numpy as np
#                 try:
#                     import plotly.figure_factory as ff
#                     class_names_list = eval_summary.get("class_names", [])
#                     cm_arr = np.array(cm_data, dtype=float)
#                     cm_norm = cm_arr / cm_arr.sum(axis=1, keepdims=True)
#                     fig = ff.create_annotated_heatmap(
#                         z=cm_norm.tolist(),
#                         x=[c.capitalize() for c in class_names_list],
#                         y=[c.capitalize() for c in class_names_list],
#                         colorscale="Blues",
#                         showscale=True,
#                     )
#                     fig.update_layout(title="Normalised Confusion Matrix")
#                     st.plotly_chart(fig, use_container_width=True)
#                 except Exception:
#                     st.info("Install plotly for an interactive confusion matrix.")

#         # ── ROC-AUC ─────────────────────────────────────────
#         roc_path = root / "outputs" / "evaluation" / "roc_curves.png"
#         if roc_path.exists():
#             st.markdown("---")
#             st.markdown("### 📈 ROC Curves")
#             st.image(str(roc_path), caption="One-vs-Rest ROC Curves", use_column_width=True)

#         roc_scores = eval_summary.get("roc_auc", {})
#         if roc_scores:
#             st.markdown("**Per-Class AUC:**")
#             auc_cols = st.columns(len(roc_scores))
#             for col, (cls, auc_val) in zip(auc_cols, roc_scores.items()):
#                 with col:
#                     st.metric(cls.capitalize(), f"{auc_val:.3f}")

#     # ── Training curves ──────────────────────────────────────
#     st.markdown("---")
#     st.markdown("### 📉 Training History")

#     if history is not None:
#         curves_path = None
#         try:
#             from src.utils import get_project_root
#             curves_path = get_project_root() / "outputs" / "training_curves.png"
#         except Exception:
#             pass

#         if curves_path and curves_path.exists():
#             st.image(str(curves_path), caption="Training & Validation Curves", use_column_width=True)
#         else:
#             try:
#                 import plotly.graph_objects as go
#                 epochs = list(range(1, len(history.get("accuracy", [])) + 1))

#                 fig = go.Figure()
#                 for metric, color, dash in [
#                     ("accuracy", "#2d7a4f", "solid"),
#                     ("val_accuracy", "#81c784", "dash"),
#                 ]:
#                     if metric in history:
#                         fig.add_trace(go.Scatter(
#                             x=epochs, y=history[metric], name=metric,
#                             line=dict(color=color, dash=dash, width=2),
#                         ))
#                 fig.update_layout(title="Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy")
#                 st.plotly_chart(fig, use_container_width=True)

#                 fig2 = go.Figure()
#                 for metric, color, dash in [
#                     ("loss", "#c62828", "solid"),
#                     ("val_loss", "#ef9a9a", "dash"),
#                 ]:
#                     if metric in history:
#                         fig2.add_trace(go.Scatter(
#                             x=epochs, y=history[metric], name=metric,
#                             line=dict(color=color, dash=dash, width=2),
#                         ))
#                 fig2.update_layout(title="Loss", xaxis_title="Epoch", yaxis_title="Loss")
#                 st.plotly_chart(fig2, use_container_width=True)
#             except Exception as exc:
#                 st.info(f"Could not plot training history: {exc}")
#     else:
#         st.info("Training history not found. Run `python -m src.train` first.")

#     # ── Class distribution ───────────────────────────────────
#     dist_path = None
#     try:
#         from src.utils import get_project_root
#         dist_path = get_project_root() / "outputs" / "class_distribution.png"
#     except Exception:
#         pass

#     if dist_path and dist_path.exists():
#         st.markdown("---")
#         st.markdown("### 📊 Dataset Class Distribution")
#         st.image(str(dist_path), caption="Class Distribution", use_column_width=True)

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: PREDICTION HISTORY ─────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# elif page == "📜 Prediction History":
#     st.markdown("# 📜 Prediction History")
#     st.markdown("Session-level history of all classifications made during this session.")
#     st.caption("ℹ️ History is not saved between sessions. No uploaded images are stored.")

#     history_entries = st.session_state.prediction_history

#     if not history_entries:
#         st.markdown(
#             """
#             <div style="text-align:center; padding: 60px; color:#4b5563;">
#               <div style="font-size:3.5rem;">📋</div>
#               <div style="margin-top:12px;">No predictions yet this session.</div>
#               <div style="font-size:0.85rem; margin-top:6px;">
#                 Go to <b>🔍 Classify Image</b> to get started.
#               </div>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#     else:
#         col_h, col_btn = st.columns([3, 1])
#         with col_h:
#             st.markdown(f"**{len(history_entries)} prediction(s) this session**")
#         with col_btn:
#             if st.button("🗑️ Clear History", type="secondary"):
#                 st.session_state.prediction_history = []
#                 st.rerun()

#         import pandas as pd
#         df = pd.DataFrame(history_entries)
#         df.columns = ["Timestamp", "Predicted Class", "Confidence", "Top Alternative"]
#         st.dataframe(df, use_container_width=True, hide_index=True)

#         # Export CSV
#         csv_data = df.to_csv(index=False).encode("utf-8")
#         st.download_button(
#             label="📥 Download as CSV",
#             data=csv_data,
#             file_name="waste_predictions.csv",
#             mime="text/csv",
#         )

#         # Class distribution of history
#         if len(history_entries) > 1:
#             st.markdown("---")
#             st.markdown("**Classification Distribution (This Session)**")
#             try:
#                 import plotly.express as px
#                 counts = df["Predicted Class"].value_counts().reset_index()
#                 counts.columns = ["Class", "Count"]
#                 fig = px.pie(counts, names="Class", values="Count",
#                              color_discrete_sequence=px.colors.qualitative.Set2)
#                 fig.update_layout(margin=dict(t=20, b=20))
#                 st.plotly_chart(fig, use_container_width=True)
#             except ImportError:
#                 st.bar_chart(df["Predicted Class"].value_counts())

# # ─────────────────────────────────────────────────────────────
# # ── PAGE: ABOUT ──────────────────────────────────────────────
# # ─────────────────────────────────────────────────────────────

# elif page == "ℹ️ About":
#     st.markdown("# ℹ️ About This Project")

#     st.markdown(
#         """
# ## Smart Waste Classification Using Deep Learning and Transfer Learning

# **A B.Tech CSE Computer Vision Mini Project**

# ---

# ### 🎯 Project Objective
# This application uses a deep learning model trained with **MobileNetV2 transfer learning**
# to classify images of waste items into six categories:
# **Cardboard, Glass, Metal, Paper, Plastic, and Trash**.

# The goal is to support responsible waste sorting and recycling through AI-assisted
# image classification.

# ---

# ### 📦 Dataset
# - **Source:** [Kaggle — Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
# - **Classes:** 6 (cardboard, glass, metal, paper, plastic, trash)
# - **License:** Please verify the Kaggle dataset license before redistribution.

# ---

# ### 🧠 Model Architecture
# ```
# Input (224 × 224 × 3)
#     ↓
# MobileNetV2 Base (ImageNet pretrained, initially frozen)
#     ↓
# GlobalAveragePooling2D
#     ↓
# Dense(128, ReLU) + BatchNormalisation
#     ↓
# Dropout(0.3)
#     ↓
# Dense(6, Softmax)  →  [cardboard, glass, metal, paper, plastic, trash]
# ```

# **Training strategy:**
# 1. **Phase 1:** Freeze MobileNetV2 base → train classification head only
# 2. **Phase 2 (optional):** Unfreeze upper layers → fine-tune with lower learning rate

# ---

# ### 🔄 Image Preprocessing Pipeline
# 1. Decode image (JPG/PNG/BMP)
# 2. Resize to 224 × 224 pixels using bilinear interpolation
# 3. Convert to float32
# 4. Apply MobileNetV2 preprocessing (scale pixel values to [-1, 1])
# 5. Expand dimensions to batch shape (1, 224, 224, 3)

# ---

# ### 📐 Evaluation Metrics
# | Metric | Description |
# |--------|-------------|
# | **Accuracy** | % of test images correctly classified |
# | **Precision** | TP / (TP + FP) per class |
# | **Recall** | TP / (TP + FN) per class |
# | **F1-Score** | Harmonic mean of precision and recall |
# | **Macro F1** | F1 averaged equally across all classes |
# | **Weighted F1** | F1 weighted by class support |
# | **ROC-AUC** | One-vs-Rest, when applicable |

# ---

# ### ⚠️ Known Limitations
# - The model was trained on specific Kaggle dataset images; performance may vary on real-world photos with different lighting, angles, or occlusion.
# - The classifier identifies the dominant visual material — it **cannot** determine local recycling eligibility or contamination.
# - CPU inference is slower than GPU inference (~1–3 seconds per image on CPU).
# - Training on CPU is slow (recommended: 5–10 hours on CPU for full dataset).

# ---

# ### ⚖️ Responsible Use
# - Recycling rules vary significantly by municipality. Always verify with your local waste management authority.
# - This tool is meant to **assist** waste sorting, not replace expert guidance.
# - Do not use predictions as the sole basis for hazardous waste disposal decisions.

# ---

# ### 🛠️ Technology Stack
# | Component | Technology |
# |-----------|-----------|
# | Language | Python 3.11 |
# | Deep Learning | TensorFlow 2.15 / Keras |
# | Model | MobileNetV2 (Transfer Learning) |
# | Computer Vision | OpenCV, Pillow |
# | Web App | Streamlit |
# | Evaluation | scikit-learn |
# | Visualisation | Matplotlib, Plotly |
# | Testing | pytest |

# ---

# ### 📁 Project Structure
# ```
# smart-waste-classification/
# ├── app.py                    # Streamlit web application
# ├── requirements.txt
# ├── config/
# │   ├── config.yaml           # Hyperparameters & paths
# │   └── recycling_guidance.json
# ├── src/
# │   ├── data_loader.py        # Dataset pipeline
# │   ├── model.py              # MobileNetV2 model builder
# │   ├── train.py              # Training script
# │   ├── evaluate.py           # Evaluation script
# │   ├── predict.py            # Inference pipeline
# │   └── utils.py              # Helpers
# ├── scripts/
# │   ├── inspect_dataset.py
# │   └── prepare_dataset.py
# ├── tests/
# │   ├── test_data_loader.py
# │   ├── test_prediction.py
# │   └── test_preprocessing.py
# ├── data/garbage/             # Dataset (not in Git)
# ├── models/                   # Trained weights (not in Git)
# ├── outputs/                  # Evaluation outputs
# └── docs/                     # Academic documentation
# ```
#         """
#     )

#     st.info(
#         "📚 For full academic documentation, see `docs/PROJECT_REPORT.md`, "
#         "`docs/VIVA_QUESTIONS.md`, and `docs/PRESENTATION_OUTLINE.md`."
#     )
"""
app.py
Smart Waste Classification — Streamlit Web Application

Pages:
  🏠 Home
  🔍 Classify Image
  📷 Webcam
  📊 Model Evaluation
  📜 Prediction History
  ℹ️  About

Run with:
  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Project root on path ─────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import streamlit as st

# ─────────────────────────────────────────────────────────────
# Page configuration — must be first Streamlit call
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com",
        "About": "Smart Waste Classification — B.Tech CSE Computer Vision Mini Project",
    },
)

# ─────────────────────────────────────────────────────────────
# Custom CSS — sustainability-themed, clean academic UI
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    :root {
        --text-color: #1f2933;
        --secondary-text-color: #4b5563;
    }
    [data-testid="stAppViewContainer"] {
        background: #f8fffe;
        color: #1f2933;
    }
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
        color: #1f2933;
    }
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
        color: #4b5563;
    }
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] {
        color: #1f2933;
    }
    [data-testid="stAlert"],
    [data-testid="stAlert"] * {
        color: #1f2933 !important;
    }
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea {
        color: #1f2933;
    }
    [data-testid="stAppViewContainer"] input::placeholder,
    [data-testid="stAppViewContainer"] textarea::placeholder {
        color: #5f6b66;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a4731 0%, #2d7a4f 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e8f5e9 !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 1rem;
        padding: 6px 0;
    }

    /* ── Headers ── */
    h1 { color: #1a4731; font-weight: 800; }
    h2 { color: #1f5f3d; font-weight: 700; }
    h3 { color: #1f5f3d; font-weight: 600; }

    /* ── Metric cards ── */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #2d7a4f;
        margin-bottom: 12px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #1a4731;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #4b5563;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* ── Prediction result box ── */
    .prediction-box {
        background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
        border: 2px solid #2d7a4f;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    }
    .prediction-class {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1a4731;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    .confidence-badge {
        display: inline-block;
        padding: 6px 20px;
        border-radius: 20px;
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 8px;
    }

    /* ── Info badges ── */
    .status-ok {
        background: #e8f5e9; color: #2d7a4f;
        padding: 4px 12px; border-radius: 12px;
        font-size: 0.85rem; font-weight: 600;
    }
    .status-warn {
        background: #fff8e1; color: #8a5a00;
        padding: 4px 12px; border-radius: 12px;
        font-size: 0.85rem; font-weight: 600;
    }
    .status-error {
        background: #ffebee; color: #c62828;
        padding: 4px 12px; border-radius: 12px;
        font-size: 0.85rem; font-weight: 600;
    }

    /* ── Category icons ── */
    .category-grid {
        display: flex; flex-wrap: wrap; gap: 12px;
    }
    .category-card {
        background: white;
        border-radius: 12px;
        padding: 16px;
        flex: 1 1 140px;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.07);
        border: 1px solid #e0e0e0;
    }
    .category-icon { font-size: 2rem; }
    .category-name { font-weight: 700; margin-top: 6px; font-size: 0.9rem; color: #333; }

    /* ── Divider ── */
    .section-divider {
        border: none; border-top: 2px solid #e0e0e0;
        margin: 24px 0;
    }

    /* ── Scrollable history table ── */
    .history-table {
        max-height: 400px; overflow-y: auto;
        border-radius: 8px;
    }

    /* ── Hide Streamlit branding ── */
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Lazy imports
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model …")
def _load_model_cached():
    """Load and cache the Keras model. Returns (model, error_message)."""
    try:
        from src.model import load_model
        model = load_model()
        return model, None
    except FileNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading model: {exc}\n{traceback.format_exc()}"


@st.cache_data(show_spinner=False)
def _load_class_names_cached():
    try:
        from src.utils import load_class_names
        return load_class_names(), None
    except FileNotFoundError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def _load_recycling_guidance():
    try:
        from src.utils import load_recycling_guidance
        return load_recycling_guidance(), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def _load_eval_summary():
    """Load evaluation summary JSON if it exists."""
    try:
        from src.utils import get_project_root
        root = get_project_root()
        path = root / "outputs" / "evaluation" / "evaluation_summary.json"
        if not path.exists():
            return None, None
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def _load_training_history():
    """Load training history JSON if it exists."""
    try:
        from src.utils import load_history
        return load_history(), None
    except Exception as exc:
        return None, str(exc)


# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────

def _init_session_state():
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    if "current_page" not in st.session_state:
        st.session_state.current_page = "🏠 Home"


_init_session_state()


def _add_to_history(class_name: str, confidence: float, top_alt: str):
    st.session_state.prediction_history.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "class": class_name,
        "confidence": f"{confidence*100:.1f}%",
        "top_alternative": top_alt,
    })


# ─────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 12px 0 20px;'>
          <div style='font-size:3rem;'>♻️</div>
          <div style='font-size:1.1rem; font-weight:800; color:#a5d6a7;'>Smart Waste</div>
          <div style='font-size:0.75rem; color:#c8e6c9; letter-spacing:0.08em;'>CLASSIFIER</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "🏠 Home",
            "🔍 Classify Image",
            "📷 Webcam",
            "📊 Model Evaluation",
            "📜 Prediction History",
            "ℹ️ About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style='font-size:0.72rem; color:#a5d6a7; padding: 8px 0;'>
        <b>B.Tech CSE — Computer Vision</b><br>
        MobileNetV2 · Transfer Learning<br>
        6 Waste Categories<br><br>
        Dataset: Kaggle Garbage Classification
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────
# ── PAGE: HOME ───────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

if page == "🏠 Home":
    # Hero
    col_title, col_logo = st.columns([4, 1])
    with col_title:
        st.markdown("# ♻️ Smart Waste Classification")
        st.markdown(
            "**AI-powered waste identification using MobileNetV2 Transfer Learning**  \n"
            "Upload a photo of any waste item and get instant classification with recycling guidance."
        )
    with col_logo:
        st.markdown("<div style='font-size:5rem;text-align:center;'>🌍</div>", unsafe_allow_html=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # System status
    st.markdown("### 🔧 System Status")

    model, model_err = _load_model_cached()
    class_names, cn_err = _load_class_names_cached()
    eval_summary, _ = _load_eval_summary()

    s_col1, s_col2, s_col3 = st.columns(3)

    with s_col1:
        if model is not None:
            st.success("✅ **Model**: Loaded & ready")
        else:
            st.warning("⚠️ **Model**: Not trained yet")

    with s_col2:
        if class_names is not None:
            st.success(f"✅ **Classes**: {len(class_names)} classes mapped")
        else:
            st.warning("⚠️ **Classes**: Run training first")

    with s_col3:
        if eval_summary is not None:
            acc = eval_summary.get("test_accuracy", 0)
            st.success(f"✅ **Evaluation**: {acc:.1%} test accuracy")
        else:
            st.info("ℹ️ **Evaluation**: Not yet run")

    if model is None:
        st.markdown("---")
        st.info(
            "**📋 Getting Started**\n\n"
            "The model hasn't been trained yet. Follow these steps:\n\n"
            "1. **Download the dataset** from [Kaggle Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)\n"
            "2. **Extract** it to `data/garbage/` in the project folder\n"
            "3. **Inspect** the dataset: `python scripts/inspect_dataset.py`\n"
            "4. **Train** the model: `python -m src.train`\n"
            "5. **Evaluate**: `python -m src.evaluate`\n"
            "6. **Restart** this Streamlit app\n\n"
            "See `README.md` for full instructions."
        )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # Waste categories
    st.markdown("### 🗂️ Supported Waste Categories")

    guidance, _ = _load_recycling_guidance()
    categories = [
        ("cardboard", "📦", "#E67E22"),
        ("glass", "🍾", "#3498DB"),
        ("metal", "🥫", "#95A5A6"),
        ("paper", "📄", "#F39C12"),
        ("plastic", "🧴", "#2ECC71"),
        ("trash", "🗑️", "#7F8C8D"),
    ]

    cat_cols = st.columns(6)
    for i, (cat, icon, color) in enumerate(categories):
        with cat_cols[i]:
            disposal = ""
            if guidance and cat in guidance:
                disposal = guidance[cat].get("disposal", "")
            st.markdown(
                f"""
                <div class="category-card" style="border-top: 4px solid {color};">
                  <div class="category-icon">{icon}</div>
                  <div class="category-name">{cat.capitalize()}</div>
                  <div style="font-size:0.72rem; color:#4b5563; margin-top:4px;">{disposal}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # How it works
    st.markdown("### ⚙️ How It Works")
    hw_cols = st.columns(4)
    steps = [
        ("📤", "Upload", "Upload a JPG/PNG photo of a waste item"),
        ("🔬", "Preprocess", "Image resized to 224×224 px, MobileNetV2 normalisation applied"),
        ("🧠", "Classify", "Deep learning model runs inference across 6 waste classes"),
        ("♻️", "Guide", "Top prediction shown with confidence and recycling guidance"),
    ]
    for col, (icon, title, desc) in zip(hw_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="text-align:center;">
                  <div style="font-size:2.2rem;">{icon}</div>
                  <div style="font-weight:700; margin-top:8px; color:#1a4731;">{title}</div>
                  <div style="font-size:0.82rem; color:#555; margin-top:4px;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # CTA
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; padding: 20px;">
          <div style="font-size:1.3rem; font-weight:700; color:#1a4731;">
            Ready to classify? Select <b>🔍 Classify Image</b> from the sidebar!
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────
# ── PAGE: CLASSIFY IMAGE ─────────────────────────────────────
# ─────────────────────────────────────────────────────────────

elif page == "🔍 Classify Image":
    st.markdown("# 🔍 Classify Waste Image")
    st.markdown("Upload an image of a waste item to classify it and receive recycling guidance.")

    model, model_err = _load_model_cached()
    class_names, cn_err = _load_class_names_cached()
    guidance, _ = _load_recycling_guidance()

    if model is None:
        st.error(
            f"⚠️ **Model not available**\n\n{model_err}\n\n"
            "Please train the model first. See the **Home** page for instructions."
        )
        st.stop()

    if class_names is None:
        st.error(
            f"⚠️ **Class names not found**\n\n{cn_err}\n\n"
            "Re-run training to regenerate `models/class_names.json`."
        )
        st.stop()

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Supported formats: JPG, JPEG, PNG, BMP. Max 200 MB.",
    )

    if uploaded_file is not None:
        col_img, col_result = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown("#### 🖼️ Uploaded Image")
            try:
                from PIL import Image
                img_pil = Image.open(uploaded_file).convert("RGB")
                st.image(img_pil, use_column_width=True, caption=uploaded_file.name)
                w, h = img_pil.size
                st.caption(f"Dimensions: {w} × {h} px  |  Size: {uploaded_file.size // 1024} KB")
            except Exception as exc:
                st.error(f"❌ Could not open image: {exc}")
                st.stop()

        with col_result:
            st.markdown("#### 🧠 Prediction")

            if st.button("🔍 Classify", type="primary", use_container_width=True):
                with st.spinner("Running inference …"):
                    try:
                        import numpy as np
                        from src.predict import predict_single

                        result = predict_single(
                            image_input=img_pil,
                            model=model,
                            class_names=class_names,
                        )

                        if not result.is_valid:
                            st.error(f"❌ Prediction failed: {result.error}")
                        else:
                            # ── Top prediction ───────────────
                            conf_pct = result.confidence * 100
                            color = result.confidence_color
                            st.markdown(
                                f"""
                                <div class="prediction-box">
                                  <div class="prediction-class">{result.predicted_class}</div>
                                  <div class="confidence-badge"
                                       style="background:{color}22; color:{color}; border:2px solid {color};">
                                    {conf_pct:.1f}% — {result.confidence_label}
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                            # ── Top 3 ───────────────────────
                            st.markdown("**Top 3 Predictions**")
                            for cls, prob in result.top_predictions(3):
                                bar_pct = int(prob * 100)
                                st.markdown(
                                    f"""
                                    <div style="margin: 4px 0;">
                                      <div style="display:flex; justify-content:space-between; font-size:0.88rem;">
                                        <span style="font-weight:600;">{cls.capitalize()}</span>
                                        <span>{prob*100:.1f}%</span>
                                      </div>
                                      <div style="background:#e0e0e0; border-radius:4px; height:8px; margin-top:2px;">
                                        <div style="background:#2d7a4f; width:{bar_pct}%;
                                                    height:8px; border-radius:4px;"></div>
                                      </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                            # ── Add to history ───────────────
                            top_alt = result.top_predictions(2)[1][0] if len(result.top_predictions(2)) > 1 else "—"
                            _add_to_history(result.predicted_class, result.confidence, top_alt)

                    except Exception as exc:
                        st.error(f"❌ Unexpected error: {exc}")
                        with st.expander("Stack trace"):
                            st.code(traceback.format_exc())

        # ── Recycling guidance ───────────────────────────────
        if guidance and "result" in dir() and hasattr(result, "predicted_class") and result.is_valid:
            cls_guidance = guidance.get(result.predicted_class, {})
            if cls_guidance:
                st.markdown("---")
                st.markdown(f"### {cls_guidance.get('icon', '♻️')} Recycling Guidance — {result.predicted_class.capitalize()}")

                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    st.markdown(f"**Disposal method:** {cls_guidance.get('disposal', 'N/A')}")
                    st.markdown(f"**Bin colour:** {cls_guidance.get('bin_color', 'N/A')}")
                    st.markdown("**Tips:**")
                    for tip in cls_guidance.get("tips", []):
                        st.markdown(f"- {tip}")

                with g_col2:
                    st.markdown("**Not accepted:**")
                    for item in cls_guidance.get("not_accepted", []):
                        st.markdown(f"- ❌ {item}")
                    impact = cls_guidance.get("environmental_impact", "")
                    if impact:
                        st.info(f"🌱 **Environmental Impact:** {impact}")

                st.caption(f"⚠️ {cls_guidance.get('disclaimer', '')}")

    else:
        # Empty state
        st.markdown(
            """
            <div style="text-align:center; padding: 60px 20px; color:#4b5563;">
              <div style="font-size:4rem;">📁</div>
              <div style="font-size:1.1rem; margin-top:12px;">Upload a waste image to get started</div>
              <div style="font-size:0.85rem; margin-top:6px;">
                Supported: JPG · JPEG · PNG · BMP
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────
# ── PAGE: WEBCAM ─────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

elif page == "📷 Webcam":
    st.markdown("# 📷 Webcam Classification")
    st.markdown("Capture an image using your webcam and classify it instantly.")

    model, model_err = _load_model_cached()
    class_names, cn_err = _load_class_names_cached()
    guidance, _ = _load_recycling_guidance()

    if model is None:
        st.error("⚠️ Model not available. Please train the model first.")
        st.stop()

    st.info(
        "ℹ️ **Note:** This feature uses Streamlit's built-in camera input (`st.camera_input`), "
        "which works in any browser without additional setup."
    )

    cam_image = st.camera_input("Point camera at a waste item and click 📸")

    if cam_image is not None:
        col_cam, col_cam_result = st.columns([1, 1], gap="large")

        with col_cam:
            st.markdown("#### 📷 Captured Frame")
            from PIL import Image as PILImage
            img_pil = PILImage.open(cam_image).convert("RGB")
            st.image(img_pil, use_column_width=True)

        with col_cam_result:
            st.markdown("#### 🧠 Classification Result")
            with st.spinner("Classifying …"):
                try:
                    from src.predict import predict_single
                    result = predict_single(
                        image_input=img_pil,
                        model=model,
                        class_names=class_names,
                    )

                    if not result.is_valid:
                        st.error(f"❌ {result.error}")
                    else:
                        conf_pct = result.confidence * 100
                        color = result.confidence_color
                        st.markdown(
                            f"""
                            <div class="prediction-box">
                              <div class="prediction-class">{result.predicted_class}</div>
                              <div class="confidence-badge"
                                   style="background:{color}22; color:{color}; border:2px solid {color};">
                                {conf_pct:.1f}% — {result.confidence_label}
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.markdown("**Top 3 Predictions**")
                        for cls, prob in result.top_predictions(3):
                            bar_pct = int(prob * 100)
                            st.markdown(
                                f"""
                                <div style="margin: 4px 0;">
                                  <div style="display:flex; justify-content:space-between; font-size:0.88rem;">
                                    <span style="font-weight:600;">{cls.capitalize()}</span>
                                    <span>{prob*100:.1f}%</span>
                                  </div>
                                  <div style="background:#e0e0e0; border-radius:4px; height:8px; margin-top:2px;">
                                    <div style="background:#2d7a4f; width:{bar_pct}%;
                                                height:8px; border-radius:4px;"></div>
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        # Recycling guidance snippet
                        if guidance:
                            cls_g = guidance.get(result.predicted_class, {})
                            if cls_g:
                                st.markdown("---")
                                st.markdown(
                                    f"**{cls_g.get('icon','♻️')} {cls_g.get('disposal','Disposal')}** · "
                                    f"{cls_g.get('bin_color','')}"
                                )
                                for tip in cls_g.get("tips", [])[:2]:
                                    st.markdown(f"- {tip}")

                        _add_to_history(
                            result.predicted_class, result.confidence,
                            result.top_predictions(2)[1][0] if len(result.top_predictions(2)) > 1 else "—"
                        )

                except Exception as exc:
                    st.error(f"❌ Classification error: {exc}")

# ─────────────────────────────────────────────────────────────
# ── PAGE: MODEL EVALUATION ───────────────────────────────────
# ─────────────────────────────────────────────────────────────

elif page == "📊 Model Evaluation":
    st.markdown("# 📊 Model Evaluation Dashboard")
    st.markdown("Real evaluation results computed on the held-out test set.")

    eval_summary, eval_err = _load_eval_summary()
    history, hist_err = _load_training_history()

    # Evaluation summary and metrics
    if eval_summary is None:
        st.error("Evaluation summary could not be loaded.")
        st.write("Error:", eval_err or "Evaluation file not found.")

        from src.utils import get_project_root

        root = get_project_root()
        eval_path = root / "outputs" / "evaluation" / "evaluation_summary.json"

        st.write("Project root:", str(root))
        st.write("Evaluation file:", str(eval_path))
        st.write("File exists:", eval_path.exists())

        if eval_path.exists():
            st.write("File size:", eval_path.stat().st_size, "bytes")

    else:
        # Summary metrics
        st.markdown("### 🎯 Test Set Performance")
        m1, m2, m3, m4, m5 = st.columns(5)

        def _metric_card(col, label, value, suffix=""):
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-value">{value}{suffix}</div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        _metric_card(m1, "Test Accuracy", f"{eval_summary.get('test_accuracy', 0):.1%}")
        _metric_card(m2, "Macro F1", f"{eval_summary.get('macro_f1', 0):.3f}")
        _metric_card(m3, "Weighted F1", f"{eval_summary.get('weighted_f1', 0):.3f}")
        _metric_card(m4, "Macro Precision", f"{eval_summary.get('macro_precision', 0):.3f}")
        _metric_card(m5, "Test Samples", str(eval_summary.get("num_test_samples", "—")))

        st.markdown("---")

        # Per-class metrics
        st.markdown("### 📋 Per-Class Metrics")
        per_class = eval_summary.get("per_class_metrics", {})

        if per_class:
            import pandas as pd

            rows = []
            for cls, metrics in per_class.items():
                rows.append({
                    "Class": cls.capitalize(),
                    "Precision": f"{metrics['precision']:.3f}",
                    "Recall": f"{metrics['recall']:.3f}",
                    "F1-Score": f"{metrics['f1_score']:.3f}",
                    "Support": metrics["support"],
                })

            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("---")

        
        # Confusion Matrix
        st.markdown("### 🔢 Confusion Matrix")

        cm_data = eval_summary.get("confusion_matrix")
        class_names_list = eval_summary.get("class_names", [])

        if cm_data:
            import numpy as np
            import plotly.graph_objects as go

            cm_arr = np.array(cm_data, dtype=float)

            row_sums = cm_arr.sum(axis=1, keepdims=True)
            cm_norm = np.divide(
                cm_arr,
                row_sums,
                out=np.zeros_like(cm_arr),
                where=row_sums != 0,
            )

            fig = go.Figure(
                data=go.Heatmap(
                    z=cm_norm,
                    x=[c.capitalize() for c in class_names_list],
                    y=[c.capitalize() for c in class_names_list],
                    colorscale="Blues",
                    text=cm_norm,
                    texttemplate="%{text:.2f}",
                    colorbar=dict(title="Ratio"),
                )
            )

            fig.update_layout(
                title="Normalised Confusion Matrix",
                xaxis_title="Predicted Label",
                yaxis_title="Actual Label",
                yaxis=dict(autorange="reversed"),
                height=550,
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Confusion matrix data not found in evaluation_summary.json.")

        
        # ROC-AUC
        st.markdown("---")
        st.markdown("### 📈 ROC-AUC Analysis")

        roc_scores = eval_summary.get("roc_auc", {})

        if roc_scores:
            import plotly.graph_objects as go

            st.markdown("**Per-Class AUC Scores:**")

            auc_cols = st.columns(len(roc_scores))

            for col, (cls, auc_val) in zip(auc_cols, roc_scores.items()):
                with col:
                    st.metric(
                        cls.capitalize(),
                        f"{auc_val:.3f}"
                    )

            fig_roc = go.Figure(
                data=[
                    go.Bar(
                        x=[cls.capitalize() for cls in roc_scores.keys()],
                        y=list(roc_scores.values()),
                        text=[f"{value:.3f}" for value in roc_scores.values()],
                        textposition="auto",
                    )
                ]
            )

            fig_roc.update_layout(
                title="ROC-AUC Score by Waste Category",
                xaxis_title="Waste Category",
                yaxis_title="AUC Score",
                yaxis=dict(range=[0, 1]),
                height=450,
            )

            st.plotly_chart(fig_roc, use_container_width=True)

        else:
            st.info("ROC-AUC scores are not available in evaluation_summary.json.")


   
    # ── Training History ──────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📉 Training History")

    if history is not None:
        import plotly.graph_objects as go

        accuracy = history.get("accuracy", [])
        val_accuracy = history.get("val_accuracy", [])
        loss = history.get("loss", [])
        val_loss = history.get("val_loss", [])

        if accuracy or val_accuracy:
            st.markdown("#### 📈 Training and Validation Accuracy")

            fig = go.Figure()

            if accuracy:
                fig.add_trace(go.Scatter(
                    x=list(range(1, len(accuracy) + 1)),
                    y=accuracy,
                    mode="lines+markers",
                    name="Training Accuracy",
                    line=dict(width=2),
                ))

            if val_accuracy:
                fig.add_trace(go.Scatter(
                    x=list(range(1, len(val_accuracy) + 1)),
                    y=val_accuracy,
                    mode="lines+markers",
                    name="Validation Accuracy",
                    line=dict(width=2, dash="dash"),
                ))

            fig.update_layout(
                xaxis_title="Epoch",
                yaxis_title="Accuracy",
                yaxis=dict(range=[0, 1]),
                height=400,
                hovermode="x unified",
            )

            st.plotly_chart(fig, use_container_width=True)

        if loss or val_loss:
            st.markdown("#### 📉 Training and Validation Loss")

            fig2 = go.Figure()

            if loss:
                fig2.add_trace(go.Scatter(
                    x=list(range(1, len(loss) + 1)),
                    y=loss,
                    mode="lines+markers",
                    name="Training Loss",
                    line=dict(width=2),
                ))

            if val_loss:
                fig2.add_trace(go.Scatter(
                    x=list(range(1, len(val_loss) + 1)),
                    y=val_loss,
                    mode="lines+markers",
                    name="Validation Loss",
                    line=dict(width=2, dash="dash"),
                ))

            fig2.update_layout(
                xaxis_title="Epoch",
                yaxis_title="Loss",
                height=400,
                hovermode="x unified",
            )

            st.plotly_chart(fig2, use_container_width=True)

        if not any([accuracy, val_accuracy, loss, val_loss]):
            st.warning("Training accuracy and loss data are not available.")

    else:
        st.info("Training history not found. Run `python -m src.train` first.")

   
    # ── Dataset Class Distribution ────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Dataset Class Distribution")

    import plotly.express as px
    import pandas as pd

    class_counts = {
        "Cardboard": 806,
        "Glass": 1002,
        "Metal": 820,
        "Paper": 1188,
        "Plastic": 964,
        "Trash": 274,
    }

    distribution_df = pd.DataFrame({
        "Waste Category": list(class_counts.keys()),
        "Number of Images": list(class_counts.values()),
    })

    fig_dist = px.bar(
        distribution_df,
        x="Waste Category",
        y="Number of Images",
        text="Number of Images",
        color="Waste Category",
        title="Number of Images per Waste Category",
    )

    fig_dist.update_traces(textposition="outside")

    fig_dist.update_layout(
        xaxis_title="Waste Category",
        yaxis_title="Number of Images",
        showlegend=False,
        height=450,
    )

    st.plotly_chart(fig_dist, use_container_width=True)

    st.metric("Total Dataset Images", sum(class_counts.values()))


# ─────────────────────────────────────────────────────────────
# ── PAGE: PREDICTION HISTORY ─────────────────────────────────
# ─────────────────────────────────────────────────────────────

elif page == "📜 Prediction History":
    st.markdown("# 📜 Prediction History")
    st.markdown("Session-level history of all classifications made during this session.")
    st.caption("ℹ️ History is not saved between sessions. No uploaded images are stored.")

    history_entries = st.session_state.prediction_history

    if not history_entries:
        st.markdown(
            """
            <div style="text-align:center; padding: 60px; color:#4b5563;">
              <div style="font-size:3.5rem;">📋</div>
              <div style="margin-top:12px;">No predictions yet this session.</div>
              <div style="font-size:0.85rem; margin-top:6px;">
                Go to <b>🔍 Classify Image</b> to get started.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:
        col_h, col_btn = st.columns([3, 1])

        with col_h:
            st.markdown(f"**{len(history_entries)} prediction(s) this session**")

        with col_btn:
            if st.button("🗑️ Clear History", type="secondary"):
                st.session_state.prediction_history = []
                st.rerun()

        import pandas as pd

        df = pd.DataFrame(history_entries)
        df.columns = [
            "Timestamp",
            "Predicted Class",
            "Confidence",
            "Top Alternative",
        ]

        st.dataframe(df, use_container_width=True, hide_index=True)

        # Export CSV
        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download as CSV",
            data=csv_data,
            file_name="waste_predictions.csv",
            mime="text/csv",
        )

    




# ─────────────────────────────────────────────────────────────
# ── PAGE: ABOUT ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

elif page == "ℹ️ About":
    st.markdown("# ℹ️ About This Project")

    st.markdown(
        """
## Smart Waste Classification Using Deep Learning and Transfer Learning

**A B.Tech CSE Computer Vision Mini Project**

---

### 🎯 Project Objective
This application uses a deep learning model trained with **MobileNetV2 transfer learning**
to classify images of waste items into six categories:
**Cardboard, Glass, Metal, Paper, Plastic, and Trash**.

The goal is to support responsible waste sorting and recycling through AI-assisted
image classification.

---

### 📦 Dataset
- **Source:** [Kaggle — Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
- **Classes:** 6 (cardboard, glass, metal, paper, plastic, trash)
- **License:** Please verify the Kaggle dataset license before redistribution.

---

### 🧠 Model Architecture
```
Input (224 × 224 × 3)
    ↓
MobileNetV2 Base (ImageNet pretrained, initially frozen)
    ↓
GlobalAveragePooling2D
    ↓
Dense(128, ReLU) + BatchNormalisation
    ↓
Dropout(0.3)
    ↓
Dense(6, Softmax)  →  [cardboard, glass, metal, paper, plastic, trash]
```

**Training strategy:**
1. **Phase 1:** Freeze MobileNetV2 base → train classification head only
2. **Phase 2 (optional):** Unfreeze upper layers → fine-tune with lower learning rate

---

### 🔄 Image Preprocessing Pipeline
1. Decode image (JPG/PNG/BMP)
2. Resize to 224 × 224 pixels using bilinear interpolation
3. Convert to float32
4. Apply MobileNetV2 preprocessing (scale pixel values to [-1, 1])
5. Expand dimensions to batch shape (1, 224, 224, 3)

---

### 📐 Evaluation Metrics
| Metric | Description |
|--------|-------------|
| **Accuracy** | % of test images correctly classified |
| **Precision** | TP / (TP + FP) per class |
| **Recall** | TP / (TP + FN) per class |
| **F1-Score** | Harmonic mean of precision and recall |
| **Macro F1** | F1 averaged equally across all classes |
| **Weighted F1** | F1 weighted by class support |
| **ROC-AUC** | One-vs-Rest, when applicable |

---

### ⚠️ Known Limitations
- The model was trained on specific Kaggle dataset images; performance may vary on real-world photos with different lighting, angles, or occlusion.
- The classifier identifies the dominant visual material — it **cannot** determine local recycling eligibility or contamination.
- CPU inference is slower than GPU inference (~1–3 seconds per image on CPU).
- Training on CPU is slow (recommended: 5–10 hours on CPU for full dataset).

---

### ⚖️ Responsible Use
- Recycling rules vary significantly by municipality. Always verify with your local waste management authority.
- This tool is meant to **assist** waste sorting, not replace expert guidance.
- Do not use predictions as the sole basis for hazardous waste disposal decisions.

---

### 🛠️ Technology Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| Deep Learning | TensorFlow 2.15 / Keras |
| Model | MobileNetV2 (Transfer Learning) |
| Computer Vision | OpenCV, Pillow |
| Web App | Streamlit |
| Evaluation | scikit-learn |
| Visualisation | Matplotlib, Plotly |
| Testing | pytest |

---

### 📁 Project Structure
```
smart-waste-classification/
├── app.py                    # Streamlit web application
├── requirements.txt
├── config/
│   ├── config.yaml           # Hyperparameters & paths
│   └── recycling_guidance.json
├── src/
│   ├── data_loader.py        # Dataset pipeline
│   ├── model.py              # MobileNetV2 model builder
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script
│   ├── predict.py            # Inference pipeline
│   └── utils.py              # Helpers
├── scripts/
│   ├── inspect_dataset.py
│   └── prepare_dataset.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_prediction.py
│   └── test_preprocessing.py
├── data/garbage/             # Dataset (not in Git)
├── models/                   # Trained weights (not in Git)
├── outputs/                  # Evaluation outputs
└── docs/                     # Academic documentation
```
        """
    )

    st.info(
        "📚 For full academic documentation, see `docs/PROJECT_REPORT.md`, "
        "`docs/VIVA_QUESTIONS.md`, and `docs/PRESENTATION_OUTLINE.md`."
    )
