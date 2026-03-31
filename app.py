"""
ANPR - Automatic Number Plate Recognition
Streamlit Web UI
"""
import streamlit as st
import pandas as pd
import cv2
import os
import glob
import subprocess
import sys
import time
from pathlib import Path

# Page config
st.set_page_config(
    page_title="ANPR — Number Plate Recognition",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a8a5c8;
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }

    .stat-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid rgba(255,255,255,0.08);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .stat-card h3 {
        color: #8b8fc7;
        font-size: 0.8rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0;
    }
    .stat-card h2 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0.3rem 0 0 0;
    }

    .match-card {
        background: linear-gradient(135deg, #0a3d0a, #1a5c1a);
        border: 1px solid rgba(74, 222, 128, 0.3);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 15px rgba(0, 100, 0, 0.15);
    }
    .match-card h4 { color: #4ade80; margin: 0 0 0.3rem 0; font-size: 1.1rem; }
    .match-card p { color: #d1fae5; margin: 0.15rem 0; font-size: 0.9rem; }

    .nomatch-card {
        background: linear-gradient(135deg, #3d0a0a, #5c1a1a);
        border: 1px solid rgba(248, 113, 113, 0.3);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 15px rgba(100, 0, 0, 0.15);
    }
    .nomatch-card h4 { color: #f87171; margin: 0 0 0.3rem 0; font-size: 1.1rem; }
    .nomatch-card p { color: #fecaca; margin: 0.15rem 0; font-size: 0.9rem; }

    .flag-card {
        background: linear-gradient(135deg, #3d2e0a, #5c441a);
        border: 1px solid rgba(251, 191, 36, 0.3);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 15px rgba(100, 80, 0, 0.15);
    }
    .flag-card h4 { color: #fbbf24; margin: 0 0 0.3rem 0; font-size: 1.1rem; }
    .flag-card p { color: #fef3c7; margin: 0.15rem 0; font-size: 0.9rem; }

    .tamper-card {
        background: linear-gradient(135deg, #4a1a00, #6b2d00);
        border: 1px solid rgba(251, 146, 60, 0.5);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 15px rgba(150, 50, 0, 0.2);
    }
    .tamper-card h4 { color: #fb923c; margin: 0 0 0.3rem 0; font-size: 1.1rem; }
    .tamper-card p { color: #fed7aa; margin: 0.15rem 0; font-size: 0.9rem; }

    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #1a1a2e);
    }
    div[data-testid="stSidebar"] label, div[data-testid="stSidebar"] p,
    div[data-testid="stSidebar"] span {
        color: #c8c5e8 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Project directory
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_file_path(filename):
    return os.path.join(PROJECT_DIR, filename)


def file_exists(filename):
    return os.path.exists(get_file_path(filename))


def run_pipeline(video_path, progress_bar, status_text):
    """Run the full ANPR pipeline."""
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'

    # Step 1: Detection
    status_text.text("🔍 Step 1/4: Detecting vehicles and reading plates...")
    progress_bar.progress(5)

    process = subprocess.Popen(
        [sys.executable, get_file_path('main.py')],
        cwd=PROJECT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env
    )

    output_lines = []
    for line in process.stdout:
        output_lines.append(line.strip())
        # Update progress based on output
        if 'STEP 2/4' in line:
            progress_bar.progress(40)
            status_text.text("📊 Step 2/4: Interpolating missing frames...")
        elif 'STEP 3/4' in line:
            progress_bar.progress(60)
            status_text.text("🎬 Step 3/4: Generating annotated video...")
        elif 'STEP 4/4' in line:
            progress_bar.progress(80)
            status_text.text("🔎 Step 4/4: Looking up plates in database...")
        elif 'ALL DONE' in line:
            progress_bar.progress(100)
            status_text.text("✅ Pipeline complete!")

    process.wait()
    return process.returncode, '\n'.join(output_lines)


def load_lookup_modules():
    """Load lookup functions."""
    sys.path.insert(0, PROJECT_DIR)
    from lookup import load_database, load_detections, lookup_plate, detect_tampered_plate
    return load_database, load_detections, lookup_plate, detect_tampered_plate


# ===================== HEADER =====================
st.markdown("""
<div class="main-header">
    <h1>🚗 Automatic Number Plate Recognition</h1>
    <p>YOLOv8 + EasyOCR powered vehicle detection and license plate recognition system</p>
</div>
""", unsafe_allow_html=True)

# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    st.markdown("---")

    # Video upload
    st.markdown("#### 📹 Input Video")
    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video containing vehicles with visible license plates"
    )

    if uploaded_file:
        video_path = get_file_path('sample.mp4')
        with open(video_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ Video uploaded: {uploaded_file.name}")

    use_existing = st.checkbox("Use existing sample.mp4", value=True,
                                help="Use the sample.mp4 already in the project folder")

    st.markdown("---")

    # Run pipeline
    st.markdown("#### 🚀 Run Pipeline")
    run_button = st.button("▶️ Run Full Detection", type="primary", use_container_width=True if hasattr(st.button, '__wrapped__') else True)

    st.markdown("---")

    # Database management
    st.markdown("#### 🗄️ Vehicle Database")
    if file_exists('vehicle_database.csv'):
        db_df = pd.read_csv(get_file_path('vehicle_database.csv'))
        st.info(f"📋 {len(db_df)} vehicles in database")
    else:
        st.warning("⚠️ No database found")

    uploaded_db = st.file_uploader(
        "Upload custom database CSV",
        type=['csv'],
        help="CSV with columns: license_plate, owner_name, phone, vehicle_type, vehicle_model, vehicle_color, city, state, registration_date, insurance_valid, status"
    )

    if uploaded_db:
        db_path = get_file_path('vehicle_database.csv')
        with open(db_path, 'wb') as f:
            f.write(uploaded_db.getbuffer())
        st.success("✅ Database updated!")
        st.rerun()

# ===================== RUN PIPELINE =====================
if run_button:
    if not file_exists('sample.mp4') and not uploaded_file:
        st.error("❌ No video file found! Upload a video or place sample.mp4 in the project folder.")
    else:
        st.markdown("### 🔄 Processing...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_expander = st.expander("📋 View Pipeline Log", expanded=False)

        returncode, output = run_pipeline(
            get_file_path('sample.mp4'), progress_bar, status_text
        )

        with log_expander:
            st.code(output[-3000:] if len(output) > 3000 else output, language='text')

        if returncode == 0:
            st.success("🎉 Pipeline completed successfully!")
            time.sleep(1)
            st.rerun()
        else:
            st.error("❌ Pipeline failed. Check the log above for details.")

# ===================== MAIN CONTENT =====================
# Check if results exist
has_results = file_exists('best_plates.csv') and file_exists('test.csv')

if has_results:
    best_plates = pd.read_csv(get_file_path('best_plates.csv'))
    all_detections = pd.read_csv(get_file_path('test.csv'))

    # Stats row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h3>Vehicles Detected</h3>
            <h2>{len(best_plates)}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <h3>Total Detections</h3>
            <h2>{len(all_detections)}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        avg_conf = best_plates['confidence'].mean() * 100
        st.markdown(f"""
        <div class="stat-card">
            <h3>Avg Confidence</h3>
            <h2>{avg_conf:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        high_conf = len(best_plates[best_plates['confidence'] > 0.7])
        st.markdown(f"""
        <div class="stat-card">
            <h3>High Confidence</h3>
            <h2>{high_conf}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 Database Lookup",
        "📊 Detected Plates",
        "🖼️ Plate Crops",
        "🎬 Output Video",
        "🗄️ Database"
    ])

    # =============== TAB 1: DATABASE LOOKUP ===============
    with tab1:
        st.markdown('<span class="step-badge">DATABASE MATCH RESULTS</span>', unsafe_allow_html=True)

        if file_exists('vehicle_database.csv'):
            load_database, load_detections_fn, lookup_plate, detect_tampered = load_lookup_modules()
            database = load_database(get_file_path('vehicle_database.csv'))
            det_list = load_detections_fn(get_file_path('best_plates.csv'))

            matches = []
            no_matches = []
            tampered_plates = []

            for detection in det_list:
                plate = detection['license_plate']
                matched_plate, details = lookup_plate(plate, database)

                # Check for tampered plates
                tamper_info = detect_tampered(plate)
                if tamper_info['is_tampered']:
                    tampered_plates.append((detection, tamper_info))

                if details:
                    matches.append((detection, matched_plate, details, tamper_info))
                else:
                    no_matches.append((detection, tamper_info))

            # Summary
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            with mcol1:
                st.metric("Total Plates", len(det_list))
            with mcol2:
                st.metric("Matches Found", len(matches), delta=f"{len(matches)}/{len(det_list)}")
            with mcol3:
                st.metric("Not in DB", len(no_matches))
            with mcol4:
                st.metric("🚨 Tampered", len(tampered_plates))

            st.markdown("---")

            # Tampered plate alerts (show first - most critical)
            if tampered_plates:
                st.markdown("#### 🚨 Tampered/Modified Plate Alerts")
                st.markdown("*Violation of Motor Vehicles Act, Section 50/177 — Fine: ₹500 to ₹5,000*")
                for det, tinfo in tampered_plates:
                    sev_colors = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}
                    reasons_html = '<br>'.join([f'🚨 {r}' for r in tinfo['reasons']])
                    st.markdown(f"""
                    <div class="tamper-card">
                        <h4>{sev_colors[tinfo['severity']]} TAMPERED PLATE — Severity: {tinfo['severity'].upper()}</h4>
                        <p>🚗 Car ID: {det['car_id']} | OCR Read: <strong>{det['license_plate']}</strong> | Confidence: {float(det['confidence']):.1%}</p>
                        <p>{reasons_html}</p>
                        <p>📋 <strong>Action:</strong> Issue challan under MV Act Sec 50/177</p>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown("---")

            # Matched vehicles
            if matches:
                st.markdown("#### ✅ Matched Vehicles")
                for det, mp, details, tinfo in matches:
                    flagged = details['insurance_valid'] == 'No' or details['status'] != 'Active'
                    is_tampered = tinfo['is_tampered']

                    if is_tampered:
                        card_class = "tamper-card"
                        flag_icon = "🚨"
                    elif flagged:
                        card_class = "flag-card"
                        flag_icon = "⚠️"
                    else:
                        card_class = "match-card"
                        flag_icon = "✅"

                    reasons = []
                    if details['insurance_valid'] == 'No':
                        reasons.append("Insurance Expired")
                    if details['status'] != 'Active':
                        reasons.append(f"Status: {details['status']}")
                    if is_tampered:
                        reasons.append(f"Tampered Plate ({tinfo['severity'].upper()})")
                    flag_text = f" | ⚠️ {', '.join(reasons)}" if reasons else ""

                    st.markdown(f"""
                    <div class="{card_class}">
                        <h4>{flag_icon} {mp} <span style="font-size:0.8rem; opacity:0.7;">(OCR: {det['license_plate']}, Confidence: {float(det['confidence']):.1%})</span></h4>
                        <p>👤 <strong>{details['owner_name']}</strong> | 📞 {details['phone']}</p>
                        <p>🚗 {details['vehicle_color']} {details['vehicle_model']} ({details['vehicle_type']}) | 📍 {details['city']}, {details['state']}</p>
                        <p>📅 Registered: {details['registration_date']} | 🛡️ Insurance: {details['insurance_valid']} | Status: {details['status']}{flag_text}</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Unmatched vehicles
            if no_matches:
                st.markdown("#### ❌ Not Found in Database")
                for det, tinfo in no_matches:
                    tamper_text = ""
                    if tinfo['is_tampered']:
                        tamper_text = f" | 🚨 TAMPERED ({tinfo['severity'].upper()}): {tinfo['reasons'][0][:60]}..."
                    st.markdown(f"""
                    <div class="nomatch-card">
                        <h4>❌ {det['license_plate']} <span style="font-size:0.8rem; opacity:0.7;">(Confidence: {float(det['confidence']):.1%})</span></h4>
                        <p>Car ID: {det['car_id']} | Frame: {det['frame_nmr']} | No matching record in vehicle database{tamper_text}</p>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ No vehicle database found. Upload one in the sidebar.")

    # =============== TAB 2: DETECTED PLATES ===============
    with tab2:
        st.markdown('<span class="step-badge">ALL DETECTED PLATES</span>', unsafe_allow_html=True)

        # Best plates table
        st.markdown("#### 🏆 Best Reading Per Vehicle")
        display_df = best_plates.copy()
        display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
        display_df['detection_score'] = display_df['detection_score'].apply(lambda x: f"{x:.3f}")
        display_df.columns = ['Car ID', 'License Plate', 'OCR Confidence', 'Frame #', 'Detection Score']
        st.dataframe(display_df, width='stretch', hide_index=True)

        # All detections
        st.markdown("---")
        st.markdown("#### 📋 All Frame-by-Frame Detections")
        st.markdown(f"*{len(all_detections)} total detections across all frames*")
        st.dataframe(all_detections, width='stretch', hide_index=True, height=400)

    # =============== TAB 3: PLATE CROPS ===============
    with tab3:
        st.markdown('<span class="step-badge">CROPPED PLATE IMAGES</span>', unsafe_allow_html=True)

        crops_dir = get_file_path('plate_crops')
        if os.path.exists(crops_dir):
            crop_files = sorted(glob.glob(os.path.join(crops_dir, '*.jpg')))

            if crop_files:
                # Filter by car ID
                car_ids = sorted(set([
                    f.split('_car')[1].replace('.jpg', '')
                    for f in crop_files if '_car' in os.path.basename(f)
                ]))

                selected_car = st.selectbox(
                    "Filter by Car ID",
                    ['All'] + car_ids,
                    help="Select a specific car to view its plate crops"
                )

                if selected_car != 'All':
                    crop_files = [f for f in crop_files if f'_car{selected_car}.jpg' in f]

                st.markdown(f"*Showing {len(crop_files)} crop images*")

                # Display crops in a grid
                cols_per_row = 4
                for i in range(0, len(crop_files), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        idx = i + j
                        if idx < len(crop_files):
                            with col:
                                img = cv2.imread(crop_files[idx])
                                if img is not None:
                                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                    basename = os.path.basename(crop_files[idx])
                                    st.image(img_rgb, caption=basename, width='stretch')
            else:
                st.info("No crop images found. Run the pipeline first.")
        else:
            st.info("No plate_crops directory found. Run the pipeline first.")

    # =============== TAB 4: OUTPUT VIDEO ===============
    with tab4:
        st.markdown('<span class="step-badge">ANNOTATED OUTPUT VIDEO</span>', unsafe_allow_html=True)

        if file_exists('out.mp4'):
            st.video(get_file_path('out.mp4'))
            st.markdown("*Video shows detected vehicles (green boxes) and license plates (red boxes) with OCR text.*")
        else:
            st.info("No output video found. Run the pipeline first.")

        if file_exists('sample.mp4'):
            with st.expander("📹 View Original Input Video"):
                st.video(get_file_path('sample.mp4'))

    # =============== TAB 5: DATABASE ===============
    with tab5:
        st.markdown('<span class="step-badge">VEHICLE DATABASE MANAGEMENT</span>', unsafe_allow_html=True)

        if file_exists('vehicle_database.csv'):
            db_df = pd.read_csv(get_file_path('vehicle_database.csv'))

            st.markdown(f"#### 📋 Current Database ({len(db_df)} records)")
            edited_db = st.data_editor(
                db_df,
                width='stretch',
                hide_index=True,
                num_rows="dynamic",
                key="db_editor"
            )

            col1, col2 = st.columns(2)
            with col1:
                if st.button("💾 Save Changes", type="primary"):
                    edited_db.to_csv(get_file_path('vehicle_database.csv'), index=False)
                    st.success("✅ Database saved!")
                    st.rerun()
            with col2:
                csv_data = edited_db.to_csv(index=False)
                st.download_button(
                    "📥 Download CSV",
                    csv_data,
                    "vehicle_database.csv",
                    "text/csv"
                )
        else:
            st.warning("No database file found.")
            if st.button("🆕 Create Empty Database"):
                cols = ['license_plate', 'owner_name', 'phone', 'vehicle_type',
                        'vehicle_model', 'vehicle_color', 'city', 'state',
                        'registration_date', 'insurance_valid', 'status']
                pd.DataFrame(columns=cols).to_csv(
                    get_file_path('vehicle_database.csv'), index=False
                )
                st.success("Created empty database!")
                st.rerun()

else:
    # No results yet - show welcome screen
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <h2 style="color: #8b8fc7;">Welcome to ANPR</h2>
        <p style="color: #6b6e9e; font-size: 1.1rem; max-width: 600px; margin: 1rem auto;">
            Upload a video in the sidebar and click <strong>Run Full Detection</strong> to get started.
            The system will detect vehicles, read license plates, and match them against your database.
        </p>
        <div style="margin-top: 2rem;">
            <p style="color: #4b4e7e;">Pipeline: Video → YOLOv8 Detection → SORT Tracking → EasyOCR → Database Lookup</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#6b6e9e; font-size:0.8rem;'>"
    "ANPR System — YOLOv8 + EasyOCR + SORT Tracker | Built with Streamlit"
    "</p>",
    unsafe_allow_html=True
)
