from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
import numpy as np
from gtts import gTTS
import base64
import io
import time
from collections import deque
import threading

app = Flask(__name__)
CORS(app)

# Traducciones expandidas - 39 palabras/gestos
TRANSLATIONS = {
    'hola': {'es': 'Hola', 'en': 'Hello', 'kaq': 'Saqirik'},
    'gracias': {'es': 'Gracias', 'en': 'Thank you', 'kaq': 'Maltyox'},
    'si': {'es': 'Sí', 'en': 'Yes', 'kaq': 'Ja\''},
    'no': {'es': 'No', 'en': 'No', 'kaq': 'Manäq'},
    'por_favor': {'es': 'Por favor', 'en': 'Please', 'kaq': 'Utz awäch'},
    'perdon': {'es': 'Perdón', 'en': 'Sorry', 'kaq': 'Toq\'ob\''},
    'adios': {'es': 'Adiós', 'en': 'Goodbye', 'kaq': 'Chik kape'},
    'buenas_noches': {'es': 'Buenas noches', 'en': 'Good night', 'kaq': 'Ütz aq\'ab\''},
    'buenos_dias': {'es': 'Buenos días', 'en': 'Good morning', 'kaq': 'Ütz saq\''},
    'como_estas': {'es': '¿Cómo estás?', 'en': 'How are you?', 'kaq': 'La ütz awäch?'},
    'bien': {'es': 'Bien', 'en': 'Good', 'kaq': 'Ütz'},
    'mal': {'es': 'Mal', 'en': 'Bad', 'kaq': 'Itzel'},
    'ayuda': {'es': 'Ayuda', 'en': 'Help', 'kaq': 'Tob\'äl'},
    'familia': {'es': 'Familia', 'en': 'Family', 'kaq': 'Achib\'il'},
    'amigo': {'es': 'Amigo', 'en': 'Friend', 'kaq': 'Wachalal'},
    'amor': {'es': 'Amor', 'en': 'Love', 'kaq': 'Loq\'oj'},
    'paz': {'es': 'Paz', 'en': 'Peace', 'kaq': 'Jamonïk'},
    'casa': {'es': 'Casa', 'en': 'Home', 'kaq': 'Jay'},
    'escuela': {'es': 'Escuela', 'en': 'School', 'kaq': 'Tijonïk jay'},
    'trabajo': {'es': 'Trabajo', 'en': 'Work', 'kaq': 'Samaj'},
    'comida': {'es': 'Comida', 'en': 'Food', 'kaq': 'Wa'},
    'agua': {'es': 'Agua', 'en': 'Water', 'kaq': 'Ya\''},
    'dinero': {'es': 'Dinero', 'en': 'Money', 'kaq': 'Pwaq'},
    'tiempo': {'es': 'Tiempo', 'en': 'Time', 'kaq': 'Ramaj'},
    'hoy': {'es': 'Hoy', 'en': 'Today', 'kaq': 'Wakami'},
    'mañana': {'es': 'Mañana', 'en': 'Tomorrow', 'kaq': 'Chwa\'q'},
    'ayer': {'es': 'Ayer', 'en': 'Yesterday', 'kaq': 'Iwir'},
    'nombre': {'es': 'Nombre', 'en': 'Name', 'kaq': 'B\'i\'aj'},
    'feliz': {'es': 'Feliz', 'en': 'Happy', 'kaq': 'Ki\'kotemal'},
    'triste': {'es': 'Triste', 'en': 'Sad', 'kaq': 'Bis\'ol'},
    'grande': {'es': 'Grande', 'en': 'Big', 'kaq': 'Nïm'},
    'pequeño': {'es': 'Pequeño', 'en': 'Small', 'kaq': 'Ch\'utin'},
    'entender': {'es': 'Entender', 'en': 'Understand', 'kaq': 'Chomaj'},
    'aprender': {'es': 'Aprender', 'en': 'Learn', 'kaq': 'Tijoj'},
    'enseñar': {'es': 'Enseñar', 'en': 'Teach', 'kaq': 'Tijob\'äl'},
    'hospital': {'es': 'Hospital', 'en': 'Hospital', 'kaq': 'Kunab\'äl'},
    'doctor': {'es': 'Doctor', 'en': 'Doctor', 'kaq': 'Aj kunäy'},
    'enfermo': {'es': 'Enfermo', 'en': 'Sick', 'kaq': 'Yawa\''},
    'sano': {'es': 'Sano', 'en': 'Healthy', 'kaq': 'Raxnaqil'},
}

class HandGestureDetector:
    def __init__(self):
        self.current_gesture = ""
        self.gesture_history = deque(maxlen=25)
        self.last_detection_time = time.time()
        self.camera_active = True
        self.lock = threading.Lock()
        
        # Parámetros de detección estrictos
        self.min_confidence = 0.70  # 70% de confianza mínima
        self.min_consecutive_frames = 15  # Mínimo 15 frames consecutivos
        self.cooldown_time = 2.5  # 2.5 segundos entre detecciones
        
        # Colores para detección de piel (ajustados)
        self.lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Patrones específicos con validación estricta
        self.gesture_patterns = {
            'hola': {
                'min_area': 12000, 'max_area': 45000,
                'min_fingers': 4, 'max_fingers': 5,
                'aspect_ratio_min': 0.7, 'aspect_ratio_max': 1.3,
                'position': ['middle', 'top']
            },
            'gracias': {
                'min_area': 8000, 'max_area': 35000,
                'min_fingers': 3, 'max_fingers': 5,
                'position': ['top'],
                'aspect_ratio_min': 0.6, 'aspect_ratio_max': 1.2
            },
            'si': {
                'min_area': 2000, 'max_area': 12000,
                'min_fingers': 0, 'max_fingers': 1,
                'aspect_ratio_min': 0.3, 'aspect_ratio_max': 0.7,
                'position': ['top', 'middle']
            },
            'no': {
                'min_area': 4000, 'max_area': 18000,
                'min_fingers': 1, 'max_fingers': 2,
                'aspect_ratio_min': 1.3, 'aspect_ratio_max': 2.5,
                'position': ['middle']
            },
            'paz': {
                'min_area': 3000, 'max_area': 16000,
                'min_fingers': 2, 'max_fingers': 2,
                'aspect_ratio_min': 0.5, 'aspect_ratio_max': 1.2,
                'position': ['middle', 'top']
            },
            'bien': {
                'min_area': 2500, 'max_area': 12000,
                'min_fingers': 0, 'max_fingers': 1,
                'aspect_ratio_min': 0.4, 'aspect_ratio_max': 0.8,
                'position': ['middle', 'top']
            },
            'amor': {
                'min_area': 8000, 'max_area': 28000,
                'min_fingers': 2, 'max_fingers': 3,
                'aspect_ratio_min': 0.8, 'aspect_ratio_max': 1.4,
                'position': ['middle']
            },
            'por_favor': {
                'min_area': 10000, 'max_area': 40000,
                'min_fingers': 4, 'max_fingers': 5,
                'aspect_ratio_min': 0.8, 'aspect_ratio_max': 1.3,
                'position': ['middle']
            },
            'ayuda': {
                'min_area': 9000, 'max_area': 38000,
                'min_fingers': 3, 'max_fingers': 5,
                'position': ['top'],
                'aspect_ratio_min': 0.6, 'aspect_ratio_max': 1.3
            },
            'adios': {
                'min_area': 11000, 'max_area': 42000,
                'min_fingers': 4, 'max_fingers': 5,
                'aspect_ratio_min': 0.7, 'aspect_ratio_max': 1.2,
                'position': ['top', 'middle']
            },
            'perdon': {
                'min_area': 6000, 'max_area': 25000,
                'min_fingers': 2, 'max_fingers': 4,
                'aspect_ratio_min': 0.6, 'aspect_ratio_max': 1.3,
                'position': ['middle']
            },
        }
    
    def set_camera_state(self, state):
        """Activar o desactivar la cámara"""
        with self.lock:
            self.camera_active = state
    
    def is_camera_active(self):
        """Verificar si la cámara está activa"""
        with self.lock:
            return self.camera_active
    
    def detect_skin(self, frame):
        """Detectar regiones de piel en la imagen"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=3)
        mask = cv2.GaussianBlur(mask, (5, 5), 100)
        
        return mask
    
    def find_hand_contours(self, mask):
        """Encontrar contornos de la mano"""
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        max_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(max_contour)
        
        if area < 2000:
            return None
        
        return max_contour
    
    def analyze_contour(self, contour, frame_shape):
        """Analizar el contorno con mayor precisión"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        hull = cv2.convexHull(contour, returnPoints=False)
        finger_count = 0
        
        if len(hull) > 3 and len(contour) > 3:
            try:
                defects = cv2.convexityDefects(contour, hull)
                
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(contour[s][0])
                        end = tuple(contour[e][0])
                        far = tuple(contour[f][0])
                        
                        a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                        b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                        c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                        
                        s = (a + b + c) / 2
                        if s > 0:
                            area_triangle = np.sqrt(s * (s - a) * (s - b) * (s - c))
                            
                            if b + c > 0:
                                angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c))
                                
                                if angle <= np.pi / 2 and d > 3000:
                                    finger_count += 1
            except:
                pass
        
        x, y, w, h = cv2.boundingRect(contour)
        
        moments = cv2.moments(contour)
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            cx, cy = 0, 0
        
        aspect_ratio = float(w) / h if h != 0 else 0
        
        third_height = frame_shape[0] / 3
        if cy < third_height:
            position = 'top'
        elif cy < 2 * third_height:
            position = 'middle'
        else:
            position = 'bottom'
        
        return {
            'area': area,
            'perimeter': perimeter,
            'fingers': finger_count,
            'aspect_ratio': aspect_ratio,
            'position': position,
            'center': (cx, cy),
            'bbox': (x, y, w, h),
            'width': w,
            'height': h
        }
    
    def validate_gesture_strict(self, hand_info, gesture_name):
        """Validación estricta del gesto basado en parámetros específicos"""
        if gesture_name not in self.gesture_patterns:
            return False
        
        pattern = self.gesture_patterns[gesture_name]
        
        # Validar área
        if not (pattern['min_area'] <= hand_info['area'] <= pattern['max_area']):
            return False
        
        # Validar dedos
        if 'min_fingers' in pattern and 'max_fingers' in pattern:
            if not (pattern['min_fingers'] <= hand_info['fingers'] <= pattern['max_fingers']):
                return False
        
        # Validar relación de aspecto
        if 'aspect_ratio_min' in pattern and 'aspect_ratio_max' in pattern:
            if not (pattern['aspect_ratio_min'] <= hand_info['aspect_ratio'] <= pattern['aspect_ratio_max']):
                return False
        
        # Validar posición
        if 'position' in pattern:
            if hand_info['position'] not in pattern['position']:
                return False
        
        return True
    
    def classify_gesture(self, hand_info):
        """Clasificar el gesto con validación estricta"""
        if not hand_info:
            return None
        
        # Probar cada patrón de gesto
        for gesture_name in self.gesture_patterns.keys():
            if self.validate_gesture_strict(hand_info, gesture_name):
                return gesture_name
        
        # Gestos sin patrón estricto (clasificación por heurística)
        area = hand_info['area']
        fingers = hand_info['fingers']
        position = hand_info['position']
        
        # Gestos adicionales basados en características generales
        if 'familia' in TRANSLATIONS and area > 18000 and fingers >= 4:
            return 'familia'
        
        if 'amigo' in TRANSLATIONS and 7000 < area < 22000 and position == 'middle':
            return 'amigo'
        
        return None
    
    def update_gesture(self, gesture):
        """Actualizar el gesto con sistema de votación estricto"""
        if gesture:
            self.gesture_history.append(gesture)
            
            if len(self.gesture_history) >= self.min_consecutive_frames:
                gesture_counts = {}
                for g in self.gesture_history:
                    gesture_counts[g] = gesture_counts.get(g, 0) + 1
                
                most_common = max(gesture_counts, key=gesture_counts.get)
                confidence = gesture_counts[most_common] / len(self.gesture_history)
                
                # Validación estricta de confianza y tiempo
                if confidence >= self.min_confidence:
                    if time.time() - self.last_detection_time >= self.cooldown_time:
                        self.current_gesture = most_common
                        self.last_detection_time = time.time()
                        return most_common
        
        return None

detector = HandGestureDetector()
camera = None
camera_lock = threading.Lock()

def get_camera():
    """Obtener o inicializar la cámara"""
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
    return camera

def release_camera():
    """Liberar la cámara"""
    global camera
    with camera_lock:
        if camera is not None and camera.isOpened():
            camera.release()
            camera = None

def generate_frames():
    """Generar frames de video con detección de gestos"""
    while True:
        if not detector.is_camera_active():
            # Generar frame negro cuando la cámara está apagada
            black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(black_frame, "CAMARA APAGADA", 
                       (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.5, (255, 255, 255), 3)
            cv2.putText(black_frame, "Presiona el boton para encender", 
                       (100, 280), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (200, 200, 200), 2)
            
            ret, buffer = cv2.imencode('.jpg', black_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.1)
            continue
        
        cam = get_camera()
        success, frame = cam.read()
        
        if not success:
            time.sleep(0.1)
            continue
        
        frame = cv2.flip(frame, 1)
        skin_mask = detector.detect_skin(frame)
        hand_contour = detector.find_hand_contours(skin_mask)
        
        if hand_contour is not None:
            hand_info = detector.analyze_contour(hand_contour, frame.shape)
            
            # Dibujar visualización mejorada
            cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
            
            if hand_info:
                x, y, w, h = hand_info['bbox']
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                
                cx, cy = hand_info['center']
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
                # Info detallada
                info_y = y - 10
                cv2.putText(frame, f"Dedos: {hand_info['fingers']}", 
                           (x, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"Area: {int(hand_info['area'])}", 
                           (x, info_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"Ratio: {hand_info['aspect_ratio']:.2f}", 
                           (x, info_y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            gesture = detector.classify_gesture(hand_info)
            if gesture:
                detector.update_gesture(gesture)
        
        # Mostrar gesto detectado
        if detector.current_gesture:
            cv2.rectangle(frame, (10, 10), (450, 90), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (450, 90), (0, 255, 0), 3)
            cv2.putText(frame, f"GESTO: {detector.current_gesture.upper()}", 
                       (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Barra de confianza
        if len(detector.gesture_history) > 0:
            gesture_counts = {}
            for g in detector.gesture_history:
                gesture_counts[g] = gesture_counts.get(g, 0) + 1
            if gesture_counts:
                most_common = max(gesture_counts, key=gesture_counts.get)
                confidence = gesture_counts[most_common] / len(detector.gesture_history)
                
                bar_width = int(confidence * 300)
                cv2.rectangle(frame, (10, frame.shape[0] - 40), (310, frame.shape[0] - 10), (50, 50, 50), -1)
                color = (0, 255, 0) if confidence >= 0.7 else (0, 165, 255)
                cv2.rectangle(frame, (10, frame.shape[0] - 40), (10 + bar_width, frame.shape[0] - 10), color, -1)
                cv2.putText(frame, f"Confianza: {int(confidence * 100)}%", 
                           (320, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Estado
        status_text = "Mano detectada" if hand_contour is not None else "Sin mano"
        cv2.rectangle(frame, (10, frame.shape[0] - 80), (250, frame.shape[0] - 50), (0, 0, 0), -1)
        cv2.putText(frame, f"Estado: {status_text}", 
                   (20, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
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

@app.route('/toggle_camera', methods=['POST'])
def toggle_camera():
    """Encender/apagar la cámara"""
    current_state = detector.is_camera_active()
    new_state = not current_state
    detector.set_camera_state(new_state)
    
    if not new_state:
        release_camera()
        # Resetear detección al apagar
        detector.current_gesture = ""
        detector.gesture_history.clear()
    
    return jsonify({
        'success': True,
        'camera_active': new_state,
        'message': 'Cámara encendida' if new_state else 'Cámara apagada'
    })

@app.route('/get_camera_state')
def get_camera_state():
    """Obtener estado actual de la cámara"""
    return jsonify({
        'camera_active': detector.is_camera_active()
    })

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
    return jsonify({'gestures': gestures, 'total': len(gestures)})

@app.route('/get_detection_params')
def get_detection_params():
    """Obtener parámetros de detección actuales"""
    return jsonify({
        'min_confidence': detector.min_confidence,
        'min_consecutive_frames': detector.min_consecutive_frames,
        'cooldown_time': detector.cooldown_time,
        'total_gestures': len(TRANSLATIONS)
    })

if __name__ == '__main__':
    print("="*70)
    print("🤟 Sistema de Reconocimiento de Lenguaje de Señas Guatemalteco")
    print("="*70)
    print("✅ Detección estricta con validación paramétrica")
    print(f"📚 Vocabulario: {len(TRANSLATIONS)} palabras/gestos")
    print(f"🎯 Confianza mínima: {int(detector.min_confidence * 100)}%")
    print(f"⏱️  Frames consecutivos: {detector.min_consecutive_frames}")
    print("🌐 Accede a: http://localhost:5000")
    print("="*70)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)