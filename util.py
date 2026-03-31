import string
import cv2
import numpy as np
import easyocr

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Allowed characters for license plates
ALLOWED_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'


def write_csv(results, output_path):
    """
    Write the results to a CSV file.

    Args:
        results (dict): Dictionary containing the results.
        output_path (str): Path to the output CSV file.
    """
    with open(output_path, 'w') as f:
        f.write('{},{},{},{},{},{},{}\n'.format('frame_nmr', 'car_id', 'car_bbox',
                                                'license_plate_bbox', 'license_plate_bbox_score', 'license_number',
                                                'license_number_score'))

        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():
                print(results[frame_nmr][car_id])
                if 'car' in results[frame_nmr][car_id].keys() and \
                   'license_plate' in results[frame_nmr][car_id].keys() and \
                   'text' in results[frame_nmr][car_id]['license_plate'].keys():
                    f.write('{},{},{},{},{},{},{}\n'.format(frame_nmr,
                                                            car_id,
                                                            '[{} {} {} {}]'.format(
                                                                results[frame_nmr][car_id]['car']['bbox'][0],
                                                                results[frame_nmr][car_id]['car']['bbox'][1],
                                                                results[frame_nmr][car_id]['car']['bbox'][2],
                                                                results[frame_nmr][car_id]['car']['bbox'][3]),
                                                            '[{} {} {} {}]'.format(
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][0],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][1],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][2],
                                                                results[frame_nmr][car_id]['license_plate']['bbox'][3]),
                                                            results[frame_nmr][car_id]['license_plate']['bbox_score'],
                                                            results[frame_nmr][car_id]['license_plate']['text'],
                                                            results[frame_nmr][car_id]['license_plate']['text_score'])
                            )
        f.close()


def preprocess_plate_image(plate_crop):
    """
    Generate multiple preprocessed versions of a license plate crop
    to maximize OCR accuracy. Returns a list of processed images.
    """
    results = []

    # Ensure minimum size - upscale small crops
    h, w = plate_crop.shape[:2]
    if h < 50 or w < 100:
        scale = max(50 / h, 100 / w, 2.0)
        plate_crop = cv2.resize(plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 1. Original color (sometimes works best)
    results.append(plate_crop.copy())

    # 2. Grayscale
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    results.append(gray)

    # 3. Grayscale + CLAHE (contrast enhancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    results.append(enhanced)

    # 4. Adaptive threshold (Gaussian)
    adaptive_thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    results.append(adaptive_thresh)

    # 5. Otsu threshold (auto-picks best threshold)
    _, otsu_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(otsu_thresh)

    # 6. Bilateral filter + threshold (reduces noise while keeping edges)
    bilateral = cv2.bilateralFilter(gray, 11, 17, 17)
    _, bilateral_thresh = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(bilateral_thresh)

    # 7. Sharpen + grayscale
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    results.append(sharpened)

    return results


def clean_text(text):
    """Remove non-alphanumeric characters and clean up OCR text."""
    text = text.upper().replace(' ', '')
    cleaned = ''.join(c for c in text if c in ALLOWED_CHARS)
    return cleaned


def read_license_plate(license_plate_crop):
    """
    Read the license plate text from the given cropped image using
    multiple preprocessing techniques. Returns the best result.

    Args:
        license_plate_crop: Cropped image containing the license plate.

    Returns:
        tuple: (license_plate_text, confidence_score) or (None, None).
    """
    # Generate multiple preprocessed versions
    preprocessed_images = preprocess_plate_image(license_plate_crop)

    best_text = None
    best_score = 0
    all_texts = []

    for img in preprocessed_images:
        try:
            detections = reader.readtext(
                img,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                paragraph=False,
                detail=1
            )
        except Exception:
            continue

        # Concatenate all detected text segments for this preprocessing
        full_text = ''
        total_score = 0
        count = 0
        for detection in detections:
            bbox, text, score = detection
            cleaned = clean_text(text)
            if len(cleaned) > 0:
                full_text += cleaned
                total_score += score
                count += 1

        if count > 0:
            avg_score = total_score / count
            all_texts.append((full_text, avg_score))

            # Prefer longer texts (more complete plate reads) with decent confidence
            # Score: weighted combination of length and OCR confidence
            weighted_score = len(full_text) * 0.3 + avg_score * 0.7

            if best_text is None or weighted_score > (len(best_text) * 0.3 + best_score * 0.7):
                best_text = full_text
                best_score = avg_score

    if best_text and len(best_text) >= 2:
        print(f"  PLATE READ: '{best_text}' (confidence: {best_score:.3f}) | All reads: {[t[0] for t in all_texts]}")
        return best_text, best_score

    return None, None


def get_car(license_plate, vehicle_track_ids):
    """
    Retrieve the vehicle coordinates and ID based on the license plate coordinates.
    Uses overlap-based matching instead of strict containment, so it works
    for bikes and motorcycles where the plate may extend beyond the vehicle bbox.

    Args:
        license_plate (tuple): Tuple containing the coordinates of the license plate (x1, y1, x2, y2, score, class_id).
        vehicle_track_ids (list): List of vehicle track IDs and their corresponding coordinates.

    Returns:
        tuple: Tuple containing the vehicle coordinates (x1, y1, x2, y2) and ID.
    """
    x1, y1, x2, y2, score, class_id = license_plate

    best_match = -1
    best_overlap = 0

    for j in range(len(vehicle_track_ids)):
        xcar1, ycar1, xcar2, ycar2, car_id = vehicle_track_ids[j]

        # Calculate overlap between license plate and vehicle bbox
        overlap_x1 = max(x1, xcar1)
        overlap_y1 = max(y1, ycar1)
        overlap_x2 = min(x2, xcar2)
        overlap_y2 = min(y2, ycar2)

        if overlap_x1 < overlap_x2 and overlap_y1 < overlap_y2:
            overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
            plate_area = (x2 - x1) * (y2 - y1)

            if plate_area > 0:
                overlap_ratio = overlap_area / plate_area
                # Accept if at least 30% of the plate overlaps with the vehicle
                if overlap_ratio > 0.3 and overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_match = j

    if best_match != -1:
        return vehicle_track_ids[best_match]

    return -1, -1, -1, -1, -1
