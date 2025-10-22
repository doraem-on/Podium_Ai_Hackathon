import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import imutils
import os
import ai_classifier  
import time

# --- ORB (FAST) CONSTANTS ---
MAX_FEATURES = 1000
GOOD_MATCH_PERCENT = 0.15
ORB_MIN_MATCHES = 10 # Minimum good matches for ORB to be considered successful

# --- ECC (ROBUST) CONSTANTS ---
ECC_TERMINATION_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000,  1e-9)
ECC_MOTION_MODEL = cv2.MOTION_HOMOGRAPHY

# Define the output directory for results and debug images
OUTPUT_DIR = os.path.join('static', 'results')
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def _convert_to_bytes(image_array):
    """Helper function to convert an OpenCV (numpy) image to bytes."""
    is_success, buffer = cv2.imencode(".jpg", image_array)
    if not is_success:
        raise ValueError("Could not encode image to JPG bytes")
    return buffer.tobytes()

def align_and_compare(baseline_path, current_path, mode="damage"):
    """
    Aligns images, finds differences, and classifies them using AI.
    Uses a hybrid ORB-then-ECC approach for robust alignment.
    """
    print(f"[ENGINE] Loading images: {os.path.basename(baseline_path)} vs {os.path.basename(current_path)}")
    img_baseline = cv2.imread(baseline_path)
    img_current = cv2.imread(current_path)

    if img_baseline is None:
        raise FileNotFoundError(f"Baseline image not found or invalid: {baseline_path}")
    if img_current is None:
        raise FileNotFoundError(f"Current image not found or invalid: {current_path}")

    # Convert to grayscale
    gray_baseline = cv2.cvtColor(img_baseline, cv2.COLOR_BGR2GRAY)
    gray_current = cv2.cvtColor(img_current, cv2.COLOR_BGR2GRAY)
    
    height, width = gray_baseline.shape
    img_current_aligned = None
    
    # --- STEP 1: HYBRID ALIGNMENT (ORB -> ECC FALLBACK) ---
    
    # Attempt 1: ORB (FAST PATH for feature-rich images)
    print(f"[ENGINE] Attempting ORB alignment (Fast Path)...")
    h = None # Homography matrix
    try:
        orb = cv2.ORB_create(MAX_FEATURES)
        keypoints1, descriptors1 = orb.detectAndCompute(gray_current, None)
        keypoints2, descriptors2 = orb.detectAndCompute(gray_baseline, None)

        if descriptors1 is not None and descriptors2 is not None and len(keypoints1) > 0 and len(keypoints2) > 0:
            matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
            matches = list(matcher.match(descriptors1, descriptors2, None))
            matches.sort(key=lambda x: x.distance, reverse=False)
            num_good_matches = int(len(matches) * GOOD_MATCH_PERCENT)
            matches = matches[:num_good_matches]

            if len(matches) >= ORB_MIN_MATCHES: # Check for sufficient good matches
                points1 = np.zeros((len(matches), 2), dtype=np.float32)
                points2 = np.zeros((len(matches), 2), dtype=np.float32)
                for i, match in enumerate(matches):
                    points1[i, :] = keypoints1[match.queryIdx].pt
                    points2[i, :] = keypoints2[match.trainIdx].pt
                
                h, mask = cv2.findHomography(points1, points2, cv2.RANSAC)
            else:
                print(f"[ENGINE] ORB found only {len(matches)} good matches (less than {ORB_MIN_MATCHES}). Considering ORB failed.")
                h = None # ORB failed if not enough good matches
        else:
            print("[ENGINE] ORB: Not enough keypoints or descriptors found. Considering ORB failed.")
            h = None # ORB failed if no keypoints/descriptors

    except cv2.error as e:
        print(f"[ENGINE] ORB alignment threw an error: {e}. Considering ORB failed.")
        h = None # Ensure h is None on error

    if h is not None:
        # ORB SUCCEEDED
        print(f"[ENGINE] ORB alignment successful.")
        img_current_aligned = cv2.warpPerspective(img_current, h, (width, height))
    else:
        # ORB FAILED: FALLBACK TO ECC (SLOW PATH for feature-poor images)
        print(f"[ENGINE] ORB failed to align. Falling back to ECC (Robust Path)... THIS MAY TAKE A MOMENT.")
        
        warp_matrix = np.eye(3, 3, dtype=np.float32)
        try:
            (cc, warp_matrix) = cv2.findTransformECC(
                gray_baseline, 
                gray_current, 
                warp_matrix, 
                ECC_MOTION_MODEL, 
                ECC_TERMINATION_CRITERIA,
                None, # No input mask
                5     # Gauss-Newton optimization
            )
            img_current_aligned = cv2.warpPerspective(
                img_current, 
                warp_matrix, 
                (width, height), 
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
            )
            print(f"[ENGINE] ECC Alignment successful.")
        except cv2.error as e:
            print(f"[ENGINE] ECC Alignment FAILED: {e}")
            print("[ENGINE] CRITICAL: Both alignment methods failed. Using unaligned images. Results will be inaccurate.")
            img_current_aligned = img_current # Desperate fallback, at least the app won't crash

    # --- STEP 2: CHANGE DETECTION (SSIM DIFFERENCING) ---
    print(f"[ENGINE] Step 2: Detecting differences...")
    
    # Use the original baseline gray image and the new aligned current image
    gray_current_aligned = cv2.cvtColor(img_current_aligned, cv2.COLOR_BGR2GRAY)

    # Compute the Structural Similarity Index (SSIM)
    (score, diff_map) = ssim(gray_baseline, gray_current_aligned, full=True)
    diff_map_uint8 = (diff_map * 255).astype("uint8")
    
    print(f"[ENGINE] SSIM Score: {score}")

    # Threshold the difference map to get a binary image of changes
    thresh = cv2.threshold(diff_map_uint8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    
    # Find contours (outlines) of the different areas
    contours = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = imutils.grab_contours(contours)

    classified_changes = [] 
    output_image = img_current_aligned.copy()

    # --- STEP 3: AI CLASSIFICATION ---
    print(f"[ENGINE] Step 3: Classifying changes (Mode: {mode})...")

    # Filter contours to get only the significant ones (noise reduction)
    significant_contours = []
    for c in contours:
        if cv2.contourArea(c) > 1500: # Aggressive noise filter (adjust as needed)
            significant_contours.append(c)
    
    print(f"[ENGINE] Found {len(contours)} total changes, {len(significant_contours)} are significant after filtering.")

    # Loop ONLY over the significant contours for AI classification
    for (i, c) in enumerate(significant_contours):
        (x, y, w, h) = cv2.boundingRect(c)
        
        # Add padding to the crop to give AI more context
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + (padding * 2)
        h = h + (padding * 2)

        # Crop the ORIGINAL baseline and the NEW aligned current image for AI
        baseline_crop = img_baseline[y:y+h, x:x+w]
        current_crop = img_current_aligned[y:y+h, x:x+w]

        try:
            baseline_bytes = _convert_to_bytes(baseline_crop)
            current_bytes = _convert_to_bytes(current_crop)
            
            # Manual Rate Limiting (Crucial for API usage)
            print(f"[ENGINE] Waiting 1 second before calling AI for change #{i+1}...")
            time.sleep(1) 
            
            print(f"[ENGINE] Sending change #{i+1} to AI...")
            classification = ai_classifier.classify_change(baseline_bytes, current_bytes, mode)
            
        except Exception as e:
            print(f"[ENGINE] Error during AI classification for change #{i+1} or byte conversion: {e}")
            classification = "Error: Could not analyze."

        # Draw the red rectangle and classification text on the output image
        cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 0, 255), 3) # Thicker box
        
        text_label = f"Change #{i+1}: {classification}"
        cv2.putText(output_image, text_label, (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        classified_changes.append({
            "id": i + 1,
            "coordinates": {"x": x, "y": y, "w": w, "h": h},
            "classification": classification
        })
        print(f"[ENGINE] Change #{i+1} classification: {classification}")

    # Save the final output image with highlights and classifications
    output_filename = f"result_{os.path.basename(current_path)}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    cv2.imwrite(output_path, output_image)
    
    # Return a dictionary with all our findings for the frontend
    return {
        "ssim_score": score,
        "change_count": len(classified_changes),
        "output_image_path": f"/static/results/{output_filename}", # Web-accessible path
        "classified_changes": classified_changes
    }