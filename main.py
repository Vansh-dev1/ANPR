from ultralytics import YOLO
import cv2
import os

import util
from sort.sort import *
from util import get_car, read_license_plate, write_csv


results = {}

mot_tracker = Sort()

# load models
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('./models/license_plate_detector.pt')

# load video
cap = cv2.VideoCapture('./sample.mp4')

# COCO class IDs: 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
vehicles = [1, 2, 3, 5, 7]

# Create directory to save cropped plate images
os.makedirs('./plate_crops', exist_ok=True)

# read frames
frame_nmr = -1
ret = True
while ret:
    frame_nmr += 1
    ret, frame = cap.read()
    if ret:
        results[frame_nmr] = {}
        # detect vehicles
        detections = coco_model(frame)[0]
        detections_ = []
        for detection in detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = detection
            if int(class_id) in vehicles:
                detections_.append([x1, y1, x2, y2, score])

        # track vehicles
        if len(detections_) == 0:
            track_ids = mot_tracker.update(np.empty((0, 5)))
        else:
            track_ids = mot_tracker.update(np.asarray(detections_))

        # detect license plates
        license_plates = license_plate_detector(frame)[0]
        for license_plate in license_plates.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = license_plate

            # assign license plate to car
            xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

            if car_id != -1:

                # crop license plate WITH padding for better OCR
                h, w = frame.shape[:2]
                pad = 10  # pixels of padding around the plate
                py1 = max(0, int(y1) - pad)
                py2 = min(h, int(y2) + pad)
                px1 = max(0, int(x1) - pad)
                px2 = min(w, int(x2) + pad)
                license_plate_crop = frame[py1:py2, px1:px2, :]

                # Save cropped plate image for verification
                crop_filename = f'./plate_crops/frame{frame_nmr}_car{int(car_id)}.jpg'
                cv2.imwrite(crop_filename, license_plate_crop)

                # read license plate number (preprocessing is now handled inside util.py)
                print(f"Frame {frame_nmr}, Car {int(car_id)}: Processing plate...")
                license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop)

                if license_plate_text is not None:
                    results[frame_nmr][car_id] = {'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                                                  'license_plate': {'bbox': [x1, y1, x2, y2],
                                                                    'text': license_plate_text,
                                                                    'bbox_score': score,
                                                                    'text_score': license_plate_text_score}}

# write results
write_csv(results, './test.csv')

# --- Save best (highest confidence) plate per car to a separate file ---
best_plates = {}  # car_id -> {text, score, frame, bbox_score}

for frame_nmr in results:
    for car_id in results[frame_nmr]:
        entry = results[frame_nmr][car_id]
        if 'license_plate' in entry and 'text' in entry['license_plate']:
            text = entry['license_plate']['text']
            score = entry['license_plate']['text_score']
            bbox_score = entry['license_plate']['bbox_score']

            if car_id not in best_plates or score > best_plates[car_id]['score']:
                best_plates[car_id] = {
                    'text': text,
                    'score': score,
                    'frame': frame_nmr,
                    'bbox_score': bbox_score
                }

with open('./best_plates.csv', 'w') as f:
    f.write('car_id,license_plate,confidence,frame_nmr,detection_score\n')
    for car_id in sorted(best_plates.keys()):
        p = best_plates[car_id]
        f.write(f'{int(car_id)},{p["text"]},{p["score"]:.4f},{p["frame"]},{p["bbox_score"]:.4f}\n')

print("\n" + "=" * 70)
print("  STEP 1/4 COMPLETE: Detection")
print("=" * 70)
print(f"  All detections      -> test.csv")
print(f"  Best plates per car -> best_plates.csv")
print(f"  Plate crop images   -> ./plate_crops/")
print(f"\n  Detected plates:")
for car_id in sorted(best_plates.keys()):
    p = best_plates[car_id]
    print(f"    Car {int(car_id):3d}: {p['text']:20s} (confidence: {p['score']:.2%}, frame: {p['frame']})")

# ============================================================
# STEP 2: Interpolate missing data
# ============================================================
print("\n" + "=" * 70)
print("  STEP 2/4: Interpolating missing frames...")
print("=" * 70)

from add_missing_data import interpolate_bounding_boxes
import csv

with open('test.csv', 'r') as file:
    reader = csv.DictReader(file)
    data = list(reader)

if len(data) > 0:
    interpolated_data = interpolate_bounding_boxes(data)
    header = ['frame_nmr', 'car_id', 'car_bbox', 'license_plate_bbox',
              'license_plate_bbox_score', 'license_number', 'license_number_score']
    with open('test_interpolated.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(interpolated_data)
    print("  Done -> test_interpolated.csv")
else:
    print("  Skipped (no detections to interpolate)")

# ============================================================
# STEP 3: Generate annotated output video
# ============================================================
print("\n" + "=" * 70)
print("  STEP 3/4: Generating annotated output video...")
print("=" * 70)

if os.path.exists('test_interpolated.csv') and len(data) > 0:
    import ast
    import pandas as pd

    vis_results = pd.read_csv('./test_interpolated.csv')

    cap2 = cv2.VideoCapture('./sample.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = cap2.get(cv2.CAP_PROP_FPS)
    width = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter('./out.mp4', fourcc, fps, (width, height))

    # Helper function for drawing borders
    def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10,
                    line_length_x=200, line_length_y=200):
        x1, y1 = top_left
        x2, y2 = bottom_right
        cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)
        cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)
        cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)
        cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)
        cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)
        cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)
        cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)
        return img

    # Get best license plate crop for each car
    license_plate_vis = {}
    for car_id_val in np.unique(vis_results['car_id']):
        max_ = np.amax(vis_results[vis_results['car_id'] == car_id_val]['license_number_score'])
        license_plate_vis[car_id_val] = {
            'license_crop': None,
            'license_plate_number': vis_results[
                (vis_results['car_id'] == car_id_val) &
                (vis_results['license_number_score'] == max_)
            ]['license_number'].iloc[0]
        }
        cap2.set(cv2.CAP_PROP_POS_FRAMES, vis_results[
            (vis_results['car_id'] == car_id_val) &
            (vis_results['license_number_score'] == max_)
        ]['frame_nmr'].iloc[0])
        ret2, frame2 = cap2.read()

        vx1, vy1, vx2, vy2 = ast.literal_eval(
            vis_results[
                (vis_results['car_id'] == car_id_val) &
                (vis_results['license_number_score'] == max_)
            ]['license_plate_bbox'].iloc[0].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
        )
        license_crop = frame2[int(vy1):int(vy2), int(vx1):int(vx2), :]
        license_crop = cv2.resize(license_crop, (int((vx2 - vx1) * 400 / (vy2 - vy1)), 400))
        license_plate_vis[car_id_val]['license_crop'] = license_crop

    frame_nmr2 = -1
    cap2.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret2 = True
    while ret2:
        ret2, frame2 = cap2.read()
        frame_nmr2 += 1
        if ret2:
            df_ = vis_results[vis_results['frame_nmr'] == frame_nmr2]
            for row_indx in range(len(df_)):
                car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(
                    df_.iloc[row_indx]['car_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
                )
                draw_border(frame2, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)),
                            (0, 255, 0), 25, line_length_x=200, line_length_y=200)

                vx1, vy1, vx2, vy2 = ast.literal_eval(
                    df_.iloc[row_indx]['license_plate_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
                )
                cv2.rectangle(frame2, (int(vx1), int(vy1)), (int(vx2), int(vy2)), (0, 0, 255), 12)

                license_crop = license_plate_vis[df_.iloc[row_indx]['car_id']]['license_crop']
                H, W, _ = license_crop.shape

                try:
                    frame2[int(car_y1) - H - 100:int(car_y1) - 100,
                           int((car_x2 + car_x1 - W) / 2):int((car_x2 + car_x1 + W) / 2), :] = license_crop

                    frame2[int(car_y1) - H - 400:int(car_y1) - H - 100,
                           int((car_x2 + car_x1 - W) / 2):int((car_x2 + car_x1 + W) / 2), :] = (255, 255, 255)

                    (text_width, text_height), _ = cv2.getTextSize(
                        license_plate_vis[df_.iloc[row_indx]['car_id']]['license_plate_number'],
                        cv2.FONT_HERSHEY_SIMPLEX, 4.3, 17)

                    cv2.putText(frame2,
                                license_plate_vis[df_.iloc[row_indx]['car_id']]['license_plate_number'],
                                (int((car_x2 + car_x1 - text_width) / 2), int(car_y1 - H - 250 + (text_height / 2))),
                                cv2.FONT_HERSHEY_SIMPLEX, 4.3, (0, 0, 0), 17)
                except:
                    pass

            out.write(frame2)

    out.release()
    cap2.release()
    print("  Done -> out.mp4")
else:
    print("  Skipped (no interpolated data)")

# ============================================================
# STEP 4: Database lookup
# ============================================================
print("\n" + "=" * 70)
print("  STEP 4/4: Looking up plates in vehicle database...")
print("=" * 70)

from lookup import load_database, load_detections, lookup_plate, print_match, print_no_match, print_separator, detect_tampered_plate

db_path = os.path.join(os.path.dirname(__file__) or '.', 'vehicle_database.csv')
detections_path = os.path.join(os.path.dirname(__file__) or '.', 'best_plates.csv')

if os.path.exists(db_path):
    database = load_database(db_path)
    det_list = load_detections(detections_path)

    print(f"\n  Database     : {len(database)} vehicles loaded")
    print(f"  Detections   : {len(det_list)} plates detected\n")

    matches = []
    no_matches = []
    tampered_plates = []

    for detection in det_list:
        plate = detection['license_plate']
        matched_plate, details = lookup_plate(plate, database)

        # Check for tampered/modified plates
        tamper_info = detect_tampered_plate(plate)
        if tamper_info['is_tampered']:
            tampered_plates.append((detection, tamper_info))

        if details:
            matches.append((detection, matched_plate, details))
            print_match(detection, matched_plate, details, tamper_info)
        else:
            no_matches.append(detection)
            print_no_match(detection, tamper_info)

    print_separator('─')
    print(f"\n  📊 SUMMARY")
    print(f"     Total Detected  : {len(det_list)}")
    print(f"     Matches Found   : {len(matches)} ✅")
    print(f"     Not in Database : {len(no_matches)} ❌")
    print(f"     Tampered Plates : {len(tampered_plates)} 🚨\n")

    if matches:
        print(f"  📋 MATCHED VEHICLES:")
        for det, mp, details in matches:
            status_icon = "⚠️ " if details['insurance_valid'] == 'No' or details['status'] != 'Active' else "✅"
            print(f"     {status_icon} {mp:15s} → {details['owner_name']:20s} ({details['vehicle_color']} {details['vehicle_model']})")
        print()

    flagged = [m for m in matches if m[2]['insurance_valid'] == 'No' or m[2]['status'] != 'Active']
    if flagged:
        print(f"  ⚠️  FLAGGED VEHICLES (Insurance/Status):")
        for det, mp, details in flagged:
            reasons = []
            if details['insurance_valid'] == 'No':
                reasons.append("Insurance Expired")
            if details['status'] != 'Active':
                reasons.append(f"Status: {details['status']}")
            print(f"     {mp} - {details['owner_name']}: {', '.join(reasons)}")
        print()

    if tampered_plates:
        print_separator('─')
        print(f"\n  🚨 TAMPERED/MODIFIED PLATE ALERTS:")
        print(f"     (Violation of Motor Vehicles Act, Section 50/177)")
        print()
        for det, tinfo in tampered_plates:
            sev_icon = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}[tinfo['severity']]
            print(f"     {sev_icon} Car {det['car_id']:3s} | Plate: {det['license_plate']:15s} | Severity: {tinfo['severity'].upper()}")
            for reason in tinfo['reasons']:
                print(f"        → {reason}")
        print()
        print(f"     📋 Recommended: Issue challan under MV Act Sec 50/177")
        print(f"        Fine: ₹500 (first offence) to ₹5,000 (repeat offence)")
        print()
else:
    print("  Skipped (vehicle_database.csv not found)")

print("=" * 70)
print("  🎉 ALL DONE! Pipeline complete.")
print("=" * 70)