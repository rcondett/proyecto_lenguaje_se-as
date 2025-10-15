from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
import numpy as np
from gtts import gTTS
import base64
import io
import time
from collections import deque

app = Flask(__name__)
CORS(app)

# Traducciones
TRANSLATIONS = {
    'hola': {
        'es': 'Hola',
        'en': 'Hello',
        'kaq': 'Saqirik'
    },
    'gracias': {
        'es': 'Gracias',
        'en': 'Thank you',
        'kaq': 'Maltyox'
    },
    'si': {
        'es': 'Sí',
        'en': 'Yes',
        'kaq': 'Ja\''
    },
    'no': {
        'es': 'No',
        'en': 'No',
        'kaq': 'Manäq'
    },
    'familia': {
        'es': 'Familia',
        'en': 'Family',
        'kaq': 'Achib\'il'
    },
    'amigo': {
        'es': 'Amigo',
        'en': 'Friend',
        'kaq': 'Wachalal'
    },
    'por_favor': {
        'es': 'Por favor',
        'en': 'Please',
        'kaq': 'Utz awäch'
    },
    'ayuda': {
        'es': 'Ayuda',
        'en': 'Help',
        'kaq': 'Tob\'äl'
    },
    'bien': {
        'es': 'Bien',
        'en': 'Good',
        'kaq': 'Ütz'
    },
    'paz': {
        'es': 'Paz',
        'en': 'Peace',
        'kaq': 'Jamonïk'
    },
    'amor': {
        'es': 'Amor',
        'en': 'Love',
        'kaq': 'Loq\'oj'
    },
    'agua': {
        'es': 'Agua',
        'en': 'Water',
        'kaq': 'Ya\''
    },
    'comida': {
        'es': 'Comida',
        'en': 'Food',
        'kaq': 'Wa'
    },
    'casa': {
        'es': 'Casa',
        'en': 'Home',
        'kaq': 'Jay'
    }
}

class HandGestureDetector:
    def __init__(self):
        self.current_gesture = ""
        self.gesture_history = deque(maxlen=20)
        self.last_detection_time = time.time()
        
        # Clasificador de manos con Haar Cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        # Colores para detección de piel
        self.lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Gestos detectables por forma y color
        self.gesture_patterns = {
            'hola': {'min_area': 8000, 'max_area': 50000, 'fingers': 5},
            'gracias': {'min_area': 6000, 'max_area': 40000, 'position': 'top'},
            'si': {'min_area': 3000, 'max_area': 15000, 'shape': 'vertical'},
            'no': {'min_area': 5000, 'max_area': 25000, 'shape': 'horizontal'},
            'paz': {'min_area': 4000, 'max_area': 20000, 'fingers': 2},
            'bien': {'min_area': 3000, 'max_area': 15000, 'shape': 'thumb'},
            'amor': {'min_area': 5000, 'max_area': 30000, 'shape': 'heart'},
        }
    
    def detect_skin(self, frame):
        """Detectar regiones de piel en la imagen"""
        # Convertir a HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Crear máscara de piel
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        # Aplicar filtros morfológicos para limpiar
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 100)
        
        return mask
    
    def find_hand_contours(self, mask):
        """Encontrar contornos de la mano"""
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Encontrar el contorno más grande (probablemente la mano)
        max_contour = max(contours, key=cv2.contourArea)
        
        area = cv2.contourArea(max_contour)
        if area < 3000:  # Muy pequeño para ser una mano
            return None
        
        return max_contour
    
    def analyze_contour(self, contour, frame_shape):
        """Analizar el contorno para determinar el gesto"""
        # Calcular área
        area = cv2.contourArea(contour)
        
        # Calcular perímetro
        perimeter = cv2.arcLength(contour, True)
        
        # Calcular convex hull
        hull = cv2.convexHull(contour, returnPoints=False)
        
        # Calcular defectos de convexidad (espacios entre dedos)
        if len(hull) > 3 and len(contour) > 3:
            defects = cv2.convexityDefects(contour, hull)
            finger_count = 0
            
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(contour[s][0])
                    end = tuple(contour[e][0])
                    far = tuple(contour[f][0])
                    
                    # Calcular longitud de los lados del triángulo
                    a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                    b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                    c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                    
                    # Calcular ángulo
                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c))
                    
                    # Si el ángulo es menor a 90 grados, contar como dedo
                    if angle <= np.pi / 2:
                        finger_count += 1
        
        # Obtener rectángulo delimitador
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calcular momentos
        moments = cv2.moments(contour)
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cx, cy = 0, 0
        
        # Calcular relación aspecto
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # Posición relativa en el frame
        position = 'top' if cy < frame_shape[0] / 3 else 'middle' if cy < 2 * frame_shape[0] / 3 else 'bottom'
        
        return {
            'area': area,
            'perimeter': perimeter,
            'fingers': finger_count,
            'aspect_ratio': aspect_ratio,
            'position': position,
            'center': (cx, cy),
            'bbox': (x, y, w, h)
        }
    
    def classify_gesture(self, hand_info):
        """Clasificar el gesto basado en la información de la mano"""
        if not hand_info:
            return None
        
        area = hand_info['area']
        fingers = hand_info['fingers']
        position = hand_info['position']
        aspect_ratio = hand_info['aspect_ratio']
        
        # HOLA: Mano abierta, área grande, varios dedos
        if 8000 < area < 50000 and fingers >= 3:
            return 'hola'
        
        # GRACIAS: Mano en posición superior
        if position == 'top' and 6000 < area < 40000:
            return 'gracias'
        
        # SÍ: Forma vertical (pulgar arriba)
        if aspect_ratio < 0.7 and 3000 < area < 15000:
            return 'si'
        
        # NO: Forma horizontal
        if aspect_ratio > 1.5 and 5000 < area < 25000:
            return 'no'
        
        # PAZ: Dos dedos (V)
        if fingers == 2 and 4000 < area < 20000:
            return 'paz'
        
        # BIEN: Forma compacta con extensión (pulgar)
        if fingers <= 1 and 3000 < area < 15000 and aspect_ratio < 0.8:
            return 'bien'
        
        # AMOR: Área media, forma específica
        if 5000 < area < 30000 and 1.5 <= fingers <= 3:
            return 'amor'
        
        # POR FAVOR: Mano abierta, área media
        if 6000 < area < 35000 and fingers >= 3:
            return 'por_favor'
        
        # AYUDA: Mano levantada, área grande
        if area > 10000 and position == 'top':
            return 'ayuda'
        
        # AMIGO: Gesto de cercanía
        if 5000 < area < 25000 and position == 'middle':
            return 'amigo'
        
        # FAMILIA: Mano abierta completa
        if area > 15000 and fingers >= 4:
            return 'familia'
        
        return None
    
    def update_gesture(self, gesture):
        """Actualizar el gesto con sistema de votación"""
        if gesture:
            self.gesture_history.append(gesture)
            
            if len(self.gesture_history) >= 10:
                # Contar frecuencias
                gesture_counts = {}
                for g in self.gesture_history:
                    gesture_counts[g] = gesture_counts.get(g, 0) + 1
                
                most_common = max(gesture_counts, key=gesture_counts.get)
                confidence = gesture_counts[most_common] / len(self.gesture_history)
                
                # Actualizar si hay confianza y ha pasado tiempo
                if confidence >= 0.5 and time.time() - self.last_detection_time > 2.0:
                    self.current_gesture = most_common
                    self.last_detection_time = time.time()
                    return most_common
        
        return None

detector = HandGestureDetector()
camera = None

def get_camera():
    """Obtener o inicializar la cámara"""
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
    return camera

def generate_frames():
    """Generar frames de video con detección de gestos"""
    cam = get_camera()
    
    while True:
        success, frame = cam.read()
        if not success:
            break
        
        # Voltear para efecto espejo
        frame = cv2.flip(frame, 1)
        
        # Detectar piel
        skin_mask = detector.detect_skin(frame)
        
        # Encontrar contornos de mano
        hand_contour = detector.find_hand_contours(skin_mask)
        
        detected_gesture = None
        
        if hand_contour is not None:
            # Analizar contorno
            hand_info = detector.analyze_contour(hand_contour, frame.shape)
            
            # Dibujar contorno
            cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
            
            # Dibujar rectángulo delimitador
            if hand_info:
                x, y, w, h = hand_info['bbox']
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                # Dibujar centro
                cx, cy = hand_info['center']
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
                # Mostrar info
                cv2.putText(frame, f"Dedos: {hand_info['fingers']}", 
                           (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, f"Area: {int(hand_info['area'])}", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Clasificar gesto
            gesture = detector.classify_gesture(hand_info)
            if gesture:
                detected_gesture = detector.update_gesture(gesture)
        
        # Mostrar gesto detectado
        if detector.current_gesture:
            cv2.rectangle(frame, (10, 10), (400, 80), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (400, 80), (0, 255, 0), 3)
            cv2.putText(frame, f"Gesto: {detector.current_gesture.upper()}", 
                       (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        
        # Información de estado
        status_text = "Mano detectada" if hand_contour is not None else "Sin mano"
        cv2.rectangle(frame, (10, frame.shape[0] - 60), (300, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.putText(frame, f"Estado: {status_text}", 
                   (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Codificar frame
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_current_gesture')
def get_current_gesture():
    gesture = detector.current_gesture
    if gesture and gesture in TRANSLATIONS:
        return jsonify({
            'gesture': gesture,
            'translations': TRANSLATIONS[gesture],
            'timestamp': time.time()
        })
    return jsonify({'gesture': None})

@app.route('/generate_audio', methods=['POST'])
def generate_audio():
    data = request.json
    text = data.get('text', '')
    lang_code = data.get('lang', 'es')
    
    lang_map = {'es': 'es', 'en': 'en', 'kaq': 'es'}
    
    try:
        tts = gTTS(text=text, lang=lang_map.get(lang_code, 'es'), slow=False)
        audio_fp = io.BytesIO()
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        audio_base64 = base64.b64encode(audio_fp.read()).decode('utf-8')
        return jsonify({'audio': audio_base64, 'success': True})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/reset_gesture', methods=['POST'])
def reset_gesture():
    detector.current_gesture = ""
    detector.gesture_history.clear()
    detector.last_detection_time = time.time()
    return jsonify({'status': 'reset', 'success': True})

@app.route('/get_available_gestures')
def get_available_gestures():
    gestures = []
    for key, value in TRANSLATIONS.items():
        gestures.append({
            'id': key,
            'name': value['es'],
            'translations': value
        })
    return jsonify({'gestures': gestures})

if __name__ == '__main__':
    print("="*60)
    print("🤟 Sistema de Reconocimiento de Lenguaje de Señas")
    print("="*60)
    print("✅ Usando detección por color de piel y contornos")
    print("🌐 Accede a: http://localhost:5000")
    print("📹 Asegúrate de tener buena iluminación")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)