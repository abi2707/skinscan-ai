import cv2
import numpy as np

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_face_region(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = image[y:y+h, x:x+w]
    return face, (x, y, w, h)

def analyze_skin(face_img):
    hsv  = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
    lab  = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    h, w = face_img.shape[:2]
    # Use central 60% of the face to avoid hair/background
    cx, cy = int(w * 0.2), int(h * 0.2)
    roi_hsv  = hsv[cy:h-cy, cx:w-cx]
    roi_lab  = lab[cy:h-cy, cx:w-cx]
    roi_gray = gray[cy:h-cy, cx:w-cx]

    # Brightness / oiliness proxy (V channel in HSV)
    avg_brightness = np.mean(roi_hsv[:, :, 2])
    # Texture via Laplacian variance — high = rough/dry, low = smooth/oily
    lap_var = cv2.Laplacian(roi_gray, cv2.CV_64F).var()
    # Redness — ratio of red-ish pixels
    b, g, r = cv2.split(face_img[cy:h-cy, cx:w-cx])
    redness = float(np.mean(r.astype(int) - g.astype(int)))
    # Uniformity — std of L channel
    l_std = float(np.std(roi_lab[:, :, 0]))

    return {
        'brightness': float(avg_brightness),
        'texture_variance': float(lap_var),
        'redness': redness,
        'uniformity': l_std,
    }

def classify_skin_type(metrics):
    b  = metrics['brightness']
    tv = metrics['texture_variance']
    r  = metrics['redness']
    u  = metrics['uniformity']

    # Oily: high brightness (shiny), low texture variance (smooth/shiny)
    oily_score = (b > 160) + (tv < 80)
    # Dry:  low brightness, high texture variance
    dry_score  = (b < 110) + (tv > 200)
    # Sensitive: high redness
    sensitive  = r > 12

    if oily_score == 2 and dry_score == 0:
        skin_type = 'Oily'
    elif dry_score == 2 and oily_score == 0:
        skin_type = 'Dry'
    elif oily_score >= 1 and dry_score >= 1:
        skin_type = 'Combination'
    elif sensitive:
        skin_type = 'Sensitive'
    else:
        skin_type = 'Normal'

    concerns = []
    if r > 12:
        concerns.append('Redness / Sensitivity')
    if tv > 250:
        concerns.append('Uneven texture')
    if u > 18:
        concerns.append('Uneven skin tone')
    if b > 165:
        concerns.append('Excess oil / shine')
    if b < 100:
        concerns.append('Dullness')

    return skin_type, concerns

ROUTINES = {
    'Oily': {
        'description': 'Your skin produces excess sebum — the goal is balance, not stripping.',
        'morning': [
            ('Cleanser',    'Gel or foaming cleanser — CeraVe Foaming, La Roche-Posay Effaclar'),
            ('Toner',       'Niacinamide toner — Paula\'s Choice BHA, COSRX AHA/BHA'),
            ('Moisturiser', 'Lightweight gel — Neutrogena Hydro Boost, Belif Aqua Bomb'),
            ('SPF',         'Matte-finish SPF 50 — Altruist, Bondi Sands Fragrance Free'),
        ],
        'evening': [
            ('Cleanser',    'Double cleanse — micellar water then gel cleanser'),
            ('Exfoliant',   'BHA (salicylic acid) 2–3×/week — Paula\'s Choice 2% BHA'),
            ('Serum',       'Niacinamide 10% to control oil — The Ordinary, COSRX'),
            ('Moisturiser', 'Oil-free gel moisturiser'),
        ],
        'tips': ['Avoid over-cleansing — it triggers more oil', 'Clay mask 1×/week', 'Blotting papers for midday shine'],
    },
    'Dry': {
        'description': 'Your skin lacks moisture and lipids — focus on hydration and barrier repair.',
        'morning': [
            ('Cleanser',    'Cream or milk cleanser — CeraVe Hydrating, Cetaphil Gentle'),
            ('Serum',       'Hyaluronic acid — The Ordinary HA 2%, Neutrogena Hydro Boost'),
            ('Moisturiser', 'Rich cream — CeraVe Moisturising Cream, La Roche-Posay Toleriane'),
            ('SPF',         'Hydrating SPF — Ultrasun, Heliocare'),
        ],
        'evening': [
            ('Cleanser',    'Same gentle cream cleanser'),
            ('Serum',       'Peptides or ceramides — The Inkey List Peptide Serum'),
            ('Moisturiser', 'Heavier night cream or facial oil — rosehip, squalane'),
            ('Occlusive',   '1–2×/week: Vaseline slugging layer on top'),
        ],
        'tips': ['Lukewarm water only — hot water strips skin', 'Apply moisturiser while still damp', 'Humidifier at night helps'],
    },
    'Combination': {
        'description': 'Oily T-zone (forehead, nose, chin), dry or normal cheeks — needs zone-specific care.',
        'morning': [
            ('Cleanser',    'Gentle foaming — CeraVe Foaming, Simple Kind to Skin'),
            ('Toner',       'Balancing toner with niacinamide'),
            ('Moisturiser', 'Lightweight lotion — use richer cream on dry areas'),
            ('SPF',         'Lightweight SPF 50'),
        ],
        'evening': [
            ('Cleanser',    'Micellar water then gentle cleanser'),
            ('Serum',       'Niacinamide on T-zone, HA on dry zones'),
            ('Moisturiser', 'Multi-masking: clay on T-zone, hydrating on cheeks'),
        ],
        'tips': ['Different products on T-zone vs cheeks is fine', 'BHA on oily zones 2×/week', 'Avoid heavy oils on the nose'],
    },
    'Sensitive': {
        'description': 'Your skin reacts easily — keep the routine minimal and fragrance-free.',
        'morning': [
            ('Cleanser',    'Ultra-gentle, fragrance-free — La Roche-Posay Toleriane, Vanicream'),
            ('Moisturiser', 'Barrier cream with ceramides — CeraVe, Aveeno Calm'),
            ('SPF',         'Mineral SPF (zinc oxide) — EltaMD UV Clear, Altruist Mineral'),
        ],
        'evening': [
            ('Cleanser',    'Same gentle cleanser'),
            ('Serum',       'Centella or madecassoside — COSRX Centella, Purito Centella'),
            ('Moisturiser', 'Fragrance-free barrier cream'),
        ],
        'tips': ['Patch test every new product', 'Introduce one product at a time', 'Avoid retinol until barrier is strong', 'Oat-based products are calming'],
    },
    'Normal': {
        'description': 'Lucky you — balanced skin. Focus on protection and anti-ageing.',
        'morning': [
            ('Cleanser',    'Gentle gel or cream — your choice based on preference'),
            ('Vitamin C',   'Antioxidant serum for glow — Timeless 20% Vit C, The Ordinary'),
            ('Moisturiser', 'Lightweight daily moisturiser'),
            ('SPF',         'SPF 50 — non-negotiable'),
        ],
        'evening': [
            ('Cleanser',    'Gentle double cleanse'),
            ('Retinol',     '2–3×/week to maintain collagen — The Ordinary 0.5%, Olay'),
            ('Moisturiser', 'Hydrating night cream'),
        ],
        'tips': ['SPF is the single best anti-ageing product', 'Stay consistent — simple routines win', 'Add AHA exfoliant 1×/week for glow'],
    },
}

def get_recommendation(skin_type):
    return ROUTINES.get(skin_type, ROUTINES['Normal'])
