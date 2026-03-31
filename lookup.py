"""
Vehicle Lookup Script
Compares detected plates from best_plates.csv against the vehicle database.
Uses fuzzy matching to handle common OCR misreads (e.g., 6→G, 0→O, 1→I).
Also detects tampered/modified number plates (e.g., '0005' shown as '5').
"""

import csv
import os
import re

# Common OCR character substitutions (what OCR reads → what it might actually be)
OCR_SUBSTITUTIONS = {
    '6': 'G', 'G': '6',
    '0': 'O', 'O': '0',
    '1': 'I', 'I': '1',
    '5': 'S', 'S': '5',
    '8': 'B', 'B': '8',
    '2': 'Z', 'Z': '2',
}

# Standard Indian plate format: XX00XX0000 (State-RTO-Series-Number)
# The numeric part at the end should be 4 digits (e.g., 0005 not just 5)
INDIAN_PLATE_PATTERN = re.compile(
    r'^([A-Z]{2})'       # State code (GJ, MH, DL, etc.)
    r'(\d{2})'           # RTO code (01-99)
    r'([A-Z]{1,3})?'     # Series letters (optional, A-ZZZ)
    r'(\d{1,4})$'        # Number (should be 4 digits if not tampered)
)


def normalize_plate(plate):
    """Remove spaces, dashes, and convert to uppercase."""
    return plate.upper().replace(' ', '').replace('-', '').replace('.', '')


def generate_variants(plate):
    """
    Generate possible plate variants by applying common OCR substitutions.
    Returns a set of plausible plate strings including the original.
    """
    plate = normalize_plate(plate)
    variants = {plate}

    # Generate single-character substitutions
    for i, char in enumerate(plate):
        if char in OCR_SUBSTITUTIONS:
            variant = plate[:i] + OCR_SUBSTITUTIONS[char] + plate[i+1:]
            variants.add(variant)

    # Also try stripping common OCR prefix/suffix noise
    # Sometimes OCR adds extra characters at the start or end
    if len(plate) > 6:
        for start in range(min(3, len(plate) - 4)):
            for end in range(len(plate), max(len(plate) - 3, 3), -1):
                sub = plate[start:end]
                if len(sub) >= 6:
                    variants.add(sub)

    return variants


def load_database(db_path):
    """Load the vehicle database CSV file."""
    database = {}
    with open(db_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            plate = normalize_plate(row['license_plate'])
            database[plate] = row
    return database


def load_detections(detections_path):
    """Load detected plates from best_plates.csv."""
    detections = []
    with open(detections_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            detections.append(row)
    return detections


def lookup_plate(detected_plate, database):
    """
    Look up a detected plate in the database using fuzzy matching.
    Returns (matched_plate, owner_details) or (None, None).
    """
    # Generate all possible variants of the detected plate
    variants = generate_variants(detected_plate)

    # Check each variant against the database
    for variant in variants:
        if variant in database:
            return variant, database[variant]

    # Also check if any database plate is a substring match (for partial reads)
    for db_plate, details in database.items():
        # Check if OCR read is contained in DB plate or vice versa (for partial matches)
        if len(detected_plate) >= 6:
            if detected_plate in db_plate or db_plate in detected_plate:
                return db_plate, details

        # Generate variants of DB plate and check overlap
        db_variants = generate_variants(db_plate)
        for dv in db_variants:
            if dv in variants:
                return db_plate, details

    return None, None


def detect_tampered_plate(plate_text):
    """
    Detect if a license plate appears to be tampered/modified.
    Common tampering: removing leading zeros from the number
    (e.g., showing '5' instead of '0005', or '74' instead of '0074').

    Indian standard plate format: GJ01AB0005
    Tampered plates might show: GJ01AB5, GJ1AB5, GJ 1 AB 5

    Returns a dict with:
      - is_tampered (bool)
      - reasons (list of strings describing issues)
      - severity ('high', 'medium', 'low')
    """
    plate = normalize_plate(plate_text)
    reasons = []
    severity = 'low'

    # Apply OCR corrections first (6→G for state code, etc.)
    corrected = plate
    if len(corrected) >= 2 and corrected[0] == '6':
        corrected = 'G' + corrected[1:]
    if len(corrected) >= 2 and corrected[1] in '0123456789':
        # Second char should be letter for state code
        pass

    # Try to parse as Indian plate
    match = INDIAN_PLATE_PATTERN.match(corrected)

    if match:
        state, rto, series, number = match.groups()
        series = series or ''

        # Check 1: Number part should be exactly 4 digits
        if len(number) < 4:
            padded = number.zfill(4)
            reasons.append(
                f"Number '{number}' appears shortened — standard format requires 4 digits ('{padded}'). "
                f"Possible tampering: digits dropped to display fancy number."
            )
            severity = 'high'

        # Check 2: RTO code with leading zero dropped (e.g., '1' instead of '01')
        # This would already be caught by the regex requiring \d{2}

    else:
        # If plate doesn't match standard format at all, try partial check
        # Extract trailing digits
        trailing_match = re.search(r'(\d{1,4})$', corrected)
        if trailing_match:
            number = trailing_match.group(1)
            if len(number) < 4 and len(corrected) < 10:
                reasons.append(
                    f"Plate '{corrected}' appears shorter than standard 10-character format. "
                    f"Trailing number '{number}' may have leading zeros removed."
                )
                severity = 'medium'

    # Check 3: Plate is unusually short (standard is 9-10 chars)
    if len(corrected) < 8 and len(corrected) >= 4:
        reasons.append(
            f"Plate length ({len(corrected)} chars) is shorter than standard (9-10 chars). "
            f"Characters may have been removed or modified."
        )
        if severity == 'low':
            severity = 'medium'

    # Check 4: Fancy/vanity number patterns (repeated digits, sequential)
    trailing_match = re.search(r'(\d{1,4})$', corrected)
    if trailing_match:
        number = trailing_match.group(1)
        if len(set(number)) == 1 and len(number) >= 2:
            reasons.append(
                f"Vanity number detected: '{number}' (all same digits). "
                f"Commonly associated with modified plates."
            )

    return {
        'is_tampered': len(reasons) > 0,
        'reasons': reasons,
        'severity': severity,
        'corrected_plate': corrected
    }


def print_separator(char='═', length=70):
    print(char * length)


def print_header():
    print_separator()
    print("  🚗  AUTOMATIC NUMBER PLATE RECOGNITION — VEHICLE LOOKUP")
    print_separator()
    print()


def print_match(detection, matched_plate, details, tamper_info=None):
    """Print a formatted match result."""
    print(f"  ┌─ Detection ─────────────────────────────────────────────┐")
    print(f"  │  Car ID      : {detection['car_id']}")
    print(f"  │  OCR Read    : {detection['license_plate']}")
    print(f"  │  Confidence  : {float(detection['confidence']):.1%}")
    print(f"  │  Matched To  : {matched_plate}")
    print(f"  ├─ Owner Details ──────────────────────────────────────────┤")
    print(f"  │  Owner Name  : {details['owner_name']}")
    print(f"  │  Phone       : {details['phone']}")
    print(f"  │  Vehicle     : {details['vehicle_color']} {details['vehicle_model']} ({details['vehicle_type']})")
    print(f"  │  City/State  : {details['city']}, {details['state']}")
    print(f"  │  Registered  : {details['registration_date']}")
    print(f"  │  Insurance   : {details['insurance_valid']}")
    print(f"  │  Status      : {details['status']}")
    if tamper_info and tamper_info['is_tampered']:
        print(f"  ├─ ⚠️  TAMPERED PLATE ALERT ({tamper_info['severity'].upper()}) ──────────────┤")
        for reason in tamper_info['reasons']:
            print(f"  │  🚨 {reason}")
        print(f"  │  📋 Action: Fine under MV Act Sec 50/177 (₹500-₹5000)")
    print(f"  └─────────────────────────────────────────────────────────┘")
    print()


def print_no_match(detection, tamper_info=None):
    """Print a formatted no-match result."""
    print(f"  ┌─ Detection ─────────────────────────────────────────────┐")
    print(f"  │  Car ID      : {detection['car_id']}")
    print(f"  │  OCR Read    : {detection['license_plate']}")
    print(f"  │  Confidence  : {float(detection['confidence']):.1%}")
    print(f"  │  Status      : ❌ NO MATCH IN DATABASE")
    if tamper_info and tamper_info['is_tampered']:
        print(f"  ├─ ⚠️  TAMPERED PLATE ALERT ({tamper_info['severity'].upper()}) ──────────────┤")
        for reason in tamper_info['reasons']:
            print(f"  │  🚨 {reason}")
        print(f"  │  📋 Action: Fine under MV Act Sec 50/177 (₹500-₹5000)")
    print(f"  └─────────────────────────────────────────────────────────┘")
    print()


def main():
    # File paths
    db_path = os.path.join(os.path.dirname(__file__), 'vehicle_database.csv')
    detections_path = os.path.join(os.path.dirname(__file__), 'best_plates.csv')

    # Check files exist
    if not os.path.exists(db_path):
        print(f"ERROR: Database file not found: {db_path}")
        print("Please create vehicle_database.csv with owner details.")
        return

    if not os.path.exists(detections_path):
        print(f"ERROR: Detections file not found: {detections_path}")
        print("Please run main.py first to generate best_plates.csv.")
        return

    # Load data
    database = load_database(db_path)
    detections = load_detections(detections_path)

    print_header()
    print(f"  Database     : {len(database)} vehicles loaded")
    print(f"  Detections   : {len(detections)} plates detected")
    print()
    print_separator('─')
    print()

    # Lookup each detected plate
    matches = []
    no_matches = []
    tampered_plates = []

    for detection in detections:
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

    # Summary
    print_separator('─')
    print()
    print(f"  📊 SUMMARY")
    print(f"     Total Detected  : {len(detections)}")
    print(f"     Matches Found   : {len(matches)} ✅")
    print(f"     Not in Database : {len(no_matches)} ❌")
    print(f"     Tampered Plates : {len(tampered_plates)} 🚨")
    print()

    if matches:
        print(f"  📋 MATCHED VEHICLES:")
        for det, mp, details in matches:
            status_icon = "⚠️ " if details['insurance_valid'] == 'No' or details['status'] != 'Active' else "✅"
            print(f"     {status_icon} {mp:15s} → {details['owner_name']:20s} ({details['vehicle_color']} {details['vehicle_model']})")
        print()

    # Flag any issues
    flagged = [m for m in matches if m[2]['insurance_valid'] == 'No' or m[2]['status'] != 'Active']
    if flagged:
        print_separator('─')
        print()
        print(f"  ⚠️  FLAGGED VEHICLES (Insurance/Status Issues):")
        for det, mp, details in flagged:
            reasons = []
            if details['insurance_valid'] == 'No':
                reasons.append("Insurance Expired")
            if details['status'] != 'Active':
                reasons.append(f"Status: {details['status']}")
            print(f"     {mp} - {details['owner_name']}: {', '.join(reasons)}")
        print()

    # Tampered plate alerts
    if tampered_plates:
        print_separator('─')
        print()
        print(f"  🚨 TAMPERED/MODIFIED PLATE ALERTS:")
        print(f"     (Violation of Motor Vehicles Act, Section 50/177)")
        print()
        for det, tinfo in tampered_plates:
            sev_icon = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}[tinfo['severity']]
            print(f"     {sev_icon} Car {det['car_id']:3s} | Plate: {det['license_plate']:15s} | Severity: {tinfo['severity'].upper()}")
            for reason in tinfo['reasons']:
                print(f"        → {reason}")
        print()
        print(f"     📋 Recommended Action: Issue challan under MV Act Sec 50/177")
        print(f"        Fine: ₹500 (first offence) to ₹5,000 (repeat offence)")
        print()

    print_separator()


if __name__ == '__main__':
    main()
