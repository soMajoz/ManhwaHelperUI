import cv2
import numpy as np
import math
from sklearn.cluster import KMeans

class StyleDetector:
    """
    Improved Style Detector for Manhwa Text.
    Detects: Solid Fill, Linear Gradient, Stroke, Outer Glow.
    """

    def __init__(self, use_ocr=False):
        self.use_ocr = use_ocr
        # Hardcoded thresholds - can be tuned
        self.STROKE_THRESHOLD = 30  # Color diff to consider as stroke
        self.GLOW_THRESHOLD = 15
        self.GRADIENT_MIN_VARIANCE = 10
        self.MIN_TEXT_AREA = 50

    def detect_styles(self, full_image, bbox):
        """
        Main entry point.
        """
        x, y, w, h = bbox
        pad = 10
        h_img, w_img = full_image.shape[:2]
        
        ix1 = int(max(0, x - pad))
        iy1 = int(max(0, y - pad))
        ix2 = int(min(w_img, x + w + pad))
        iy2 = int(min(h_img, y + h + pad))
        
        roi = full_image[iy1:iy2, ix1:ix2].copy()

        
        if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
            return self._empty_result()

        # Denoise
        roi_clean = cv2.fastNlMeansDenoisingColored(roi, None, 3, 3, 5, 11)

        # 1. Find Text Mask
        text_mask = self._find_text_mask(roi_clean)
        
        if text_mask is None:
            # Fallback: analyze center crop
            return self._analyze_fallback(roi_clean)

        # 2. Analyze Fill (Solid vs Gradient) vs Masked Stroke
        # We pass the raw text_mask because _analyze_fill now does internal separation
        fill_style = self._analyze_fill(roi_clean, text_mask)

        # 3. Analyze Stroke & Glow (External)
        effects = self._analyze_effects(roi_clean, text_mask, fill_style['main_color_rgb'])

        # Compile Result
        result = self._empty_result()
        
        # Fill
        if fill_style['type'] == 'gradient':
            result['gradient'] = {
                'enabled': True,
                'colors': [self._rgb_to_hex(pd) for pd in fill_style['colors']], # order: start, end
                'angle': round(fill_style['angle'])
            }
            # For backward compatibility / simple display, set text_color to start color
            result['text_color'] = self._rgb_to_hex(fill_style['colors'][0])
        else:
            result['text_color'] = self._rgb_to_hex(fill_style['color'])

        # Stroke Logic:
        # Prioritize External Stroke detected by _analyze_effects
        # If not found, check if _analyze_fill found a stroke inside the mask
        
        final_stroke = None
        if effects['stroke']:
            final_stroke = effects['stroke']
        elif fill_style['mask_stroke']:
            # We found a stroke INSIDE the mask
            final_stroke = fill_style['mask_stroke']
            final_stroke['size'] = 2 # Default for inner stroke if unknown

        if final_stroke:
            result['stroke'] = {
                'enabled': True,
                'color': self._rgb_to_hex(final_stroke['color']),
                'size': int(final_stroke['size']),
                'position': 'outside' # assumed
            }

        # Glow
        if effects['glow']:
            result['glow'] = {
                'enabled': True,
                'color': self._rgb_to_hex(effects['glow']['color']),
                'size': int(effects['glow']['size']),
                'opacity': 75 # estimated
            }
            
        return result

    def _find_text_mask(self, img):
        """
        Attempts to find the text. 
        Assumption: Text is high contrast relative to background.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Method 1: Otsu
        _, mask1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Method 2: Canny
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        mask2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        cv2.fillHoles = False # manually fill holes if needed, but usually morph close is enough
        
        # Analyze masks
        candidates = [mask1, mask2]
        best_mask = None
        best_score = -1
        
        center_x, center_y = w//2, h//2
        
        for m in candidates:
            # Score based on centrality and density
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            mask_area = cv2.countNonZero(m)
            if mask_area < 20 or mask_area > w*h*0.9:
                continue
                
            # Distance from center score
            score = 0
            for c in cnts:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    dist = math.sqrt((cx-center_x)**2 + (cy-center_y)**2)
                    score += M["m00"] / (dist + 1.0)
            
            if score > best_score:
                best_score = score
                best_mask = m
                
        return best_mask

    def _analyze_fill(self, img, mask):
        """
        Analyze the pixels INSIDE the binary mask to determine:
        1. Is there a stroke included in the mask?
        2. Is the fill solid or gradient?
        """
        points = np.column_stack(np.where(mask > 0))
        if len(points) == 0:
            return {'type': 'solid', 'color': (0,0,0), 'main_color_rgb': (0,0,0), 'mask_stroke': None}

        pixels = img[mask > 0]
        
        # K-Means with K=2 to see if we have Fill + Stroke inside the mask
        if len(pixels) > 50:
             criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
             ret, labels, centers = cv2.kmeans(pixels.astype(np.float32), 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
             
             # Analyze clusters
             c0 = pixels[labels.flatten() == 0]
             c1 = pixels[labels.flatten() == 1]
             
             if len(c0) > len(pixels)*0.1 and len(c1) > len(pixels)*0.1:
                 # We have two significant colors. 
                 # Check if they are distinct
                 center0 = centers[0]
                 center1 = centers[1]
                 dist = np.linalg.norm(center0 - center1)
                 
                 if dist > 20: # Distinct colors
                     # Determine which is Fill and which is Stroke
                     # Heuristic: Fill is usually closer to the center of the blobs
                     
                     # Calculate average distance to nearest zero-pixel (distance transform)
                     dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                     dist_vals = dist_map[mask > 0]
                     
                     d0 = np.mean(dist_vals[labels.flatten() == 0])
                     d1 = np.mean(dist_vals[labels.flatten() == 1])
                     
                     if d0 > d1:
                         # 0 is Fill (deeper inside), 1 is Stroke
                         fill_pixels = c0
                         fill_center = center0
                         stroke_center = center1
                         mask_stroke = {'color': stroke_center, 'size': 0} # Size unknown yet
                     else:
                         fill_pixels = c1
                         fill_center = center1
                         stroke_center = center0
                         mask_stroke = {'color': stroke_center, 'size': 0}
                     
                     # Now analyze Fill for Gradient
                     return self._analyze_gradient_in_pixels(fill_pixels, points[labels.flatten() == (0 if d0 > d1 else 1)], fill_center, mask_stroke)

        # If single color or failed separation, assume whole mask is Fill
        return self._analyze_gradient_in_pixels(pixels, points, np.median(pixels, axis=0), None)

    def _analyze_gradient_in_pixels(self, pixels, points, main_color, mask_stroke):
        # 1. Check Color Variance
        std_dev = np.std(pixels, axis=0)
        max_std = np.max(std_dev)
        
        if max_std < 15:
            return {'type': 'solid', 'color': main_color, 'main_color_rgb': main_color, 'mask_stroke': mask_stroke}
            
        # 2. Gradient Detection (PCA)
        # Convert to LAB L-channel
        pixels_lab = cv2.cvtColor(pixels.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2Lab).reshape(-1, 3)
        l_channel = pixels_lab[:, 0].astype(float)
        
        ys = points[:, 0]
        xs = points[:, 1]
        
        # Plane fitting: L = a*y + b*x + c
        A = np.column_stack((ys, xs, np.ones_like(ys)))
        try:
            res, _, _, _ = np.linalg.lstsq(A, l_channel, rcond=None)
            a = float(res[0])
            b = float(res[1])
            c = float(res[2])
            
            magnitude = math.sqrt(a**2 + b**2)
            
            # Threshold for gradient
            if magnitude < 0.2:
                 return {'type': 'solid', 'color': main_color, 'main_color_rgb': main_color, 'mask_stroke': mask_stroke}
            
            angle_rad = math.atan2(a, b)
            angle_deg = math.degrees(angle_rad)
            
            # Get ends
            projections = ys * a + xs * b
            p_min_idx = np.argmin(projections)
            p_max_idx = np.argmax(projections)
            
            c_start = pixels[p_min_idx]
            c_end = pixels[p_max_idx]
            
            if np.linalg.norm(c_start - c_end) < 20: # Weak gradient
                 return {'type': 'solid', 'color': main_color, 'main_color_rgb': main_color, 'mask_stroke': mask_stroke}
                 
            return {
                'type': 'gradient',
                'colors': [c_start, c_end],
                'angle': angle_deg,
                'main_color_rgb': main_color,
                'mask_stroke': mask_stroke
            }
            
        except:
             return {'type': 'solid', 'color': main_color, 'main_color_rgb': main_color, 'mask_stroke': mask_stroke}

    def _analyze_effects(self, img, text_mask, text_color_rgb):
        """
        Detects Stroke and Outer Glow.
        """
        # 1. Stroke
        # Expand mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(text_mask, kernel, iterations=2)
        stroke_region = cv2.subtract(dilated, text_mask)
        
        # Get pixels
        stroke_pixels = img[stroke_region > 0]
        if len(stroke_pixels) < 10:
            stroke_data = None
        else:
            median_stroke = np.median(stroke_pixels, axis=0)
            
            # Diff from text
            diff = np.linalg.norm(median_stroke - text_color_rgb)
            
            if diff > 20:
                # Confirm it's consistent
                stroke_std = np.std(stroke_pixels, axis=0)
                if np.max(stroke_std) < 40: # If variance is too high, it's garbage background
                    stroke_data = {
                        'color': median_stroke,
                        'size': 3 # Estimate
                    }
                else:
                    stroke_data = None
            else:
                stroke_data = None
        
        # 2. Outer Glow
        # Look further out
        # If stroke exists, dilate from stroke
        base = dilated if stroke_data else text_mask
        
        dilated2 = cv2.dilate(base, kernel, iterations=5)
        glow_region = cv2.subtract(dilated2, base)
        
        glow_pixels = img[glow_region > 0]
        if len(glow_pixels) < 50:
             glow_data = None
        else:
             median_glow = np.median(glow_pixels, axis=0)
             # Compare with stroke or text
             ref_color = stroke_data['color'] if stroke_data else text_color_rgb
             
             diff = np.linalg.norm(median_glow - ref_color)
             
             if diff > 20: 
                 # Check against background (corners of ROI)
                 bg_pixels = np.concatenate([img[0:5, 0:5], img[-5:, -5:]]).reshape(-1, 3)
                 bg_median = np.median(bg_pixels, axis=0)
                 
                 diff_bg = np.linalg.norm(median_glow - bg_median)
                 
                 # If glow is distinct from BG
                 if diff_bg > 15:
                     glow_data = {
                         'color': median_glow,
                         'size': 10
                     }
                 else:
                     glow_data = None
             else:
                 glow_data = None
                 
        return {'stroke': stroke_data, 'glow': glow_data}

    def _analyze_fallback(self, img):
        # Simplistic
        return {
            'text_color': '#000000',
            'stroke': {'enabled': False},
            'gradient': {'enabled': False},
            'glow': {'enabled': False}
        }

    def _empty_result(self):
        return {
            'text_color': '#000000',
            'stroke': {'enabled': False},
            'gradient': {'enabled': False},
            'glow': {'enabled': False}
        }
        
    def _rgb_to_hex(self, rgb):
        r, g, b = [int(max(0, min(255, x))) for x in rgb]
        # In OpenCV RGB is BGR actually if we didn't convert
        # But my logic extracted 'img' which is BGR.
        # So 'rgb' here is actually BGR.
        return "#{:02x}{:02x}{:02x}".format(b, g, r) # R, G, B


# ========== ИСПОЛЬЗОВАНИЕ ==========

if __name__ == "__main__":
    # БЕЗ OCR (рекомендуется - быстрее и надежнее)
    detector = StyleDetector(use_ocr=False)

    # С OCR (медленнее, но иногда точнее)
    # detector = StyleDetector(use_ocr=True)

    image = cv2.imread("manhwa_page.jpg") # Example file
    if image is not None:
        bubble_bbox = (100, 50, 200, 150)

        result = detector.detect_styles(image, bubble_bbox)

        print("\n=== РЕЗУЛЬТАТ ===")
        print(f"Цвет текста: {result['text_color']}")
        print(f"Обводка: {'✓' if result['stroke'].get('enabled') else '✗'}")
        if result['stroke'].get('enabled'):
            print(f"  Цвет: {result['stroke']['color']}, Ширина: {result['stroke']['size']}px")
        print(f"Градиент: {'✓' if result['gradient'].get('enabled') else '✗'}")
        if result['gradient'].get('enabled'):
            print(f"  Цвета: {result['gradient']['colors']}, Угол: {result['gradient']['angle']}°")
        print(f"Свечение: {'✓' if result['glow'].get('enabled') else '✗'}")

