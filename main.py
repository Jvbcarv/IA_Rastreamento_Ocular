import cv2
import pyautogui
import time as _time
from calibracao_robusta import calibrar_com_camera
from env.gazetracking.gaze_tracking import GazeTracking
import collections
import numpy as np
import os

# Tentar importar PyTorch para usar os modelos .pth
try:
    import torch
    import torch.nn as nn
    PYTORCH_AVAILABLE = True
    print("PyTorch disponivel - modelos .pth serao carregados")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch nao disponivel - usando rastreamento padrao")

# Classe GazeNet (modelo treinado com imagens)
class GazeNet(nn.Module):
    """Rede neural treinada para eye-tracking"""
    def __init__(self):
        super(GazeNet, self).__init__()
        
        # Camadas convolucionais
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Camadas fully-connected
        self.fc1 = nn.Linear(64 * 56 * 56, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)  # saída: (gaze_x, gaze_y)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # Conv layers
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x

# Função para carregar modelo treinado
def load_trained_model():
    """Carrega modelo treinado (GazeNet)"""
    if not PYTORCH_AVAILABLE:
        return None
    
    # Priorizar modelo treinado, depois fallback para antigos
    model_paths = [
        "modelo_treinado.pth",
        r"C:\Users\jovan\Downloads\blinkmain\modelo_treinado.pth",
        r"C:\Users\jovan\Downloads\blinkmain\melhor_modelo_eyetracking_CORRIGIDO.pth",
        r"C:\Users\jovan\Downloads\blinkmain\modelo_eyetracking_LR_FIXO.pth",
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                model = GazeNet()
                state_dict = torch.load(model_path, map_location='cpu')
                
                # Se for um checkpoint com 'state_dict', extrair
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                
                # Carregar com flexibilidade
                model.load_state_dict(state_dict, strict=False)
                model.eval()
                model._is_pretrained = True
                print(f"✓ Modelo treinado carregado: {model_path}")
                return model
            except Exception as e:
                print(f"Erro ao carregar {model_path}: {e}")
                continue
    
    print("✗ Nenhum modelo treinado encontrado. Usando GazeNet com pesos aleatórios.")
    fallback = GazeNet()
    fallback._is_pretrained = False
    return fallback

# Função para processar frame e fazer predição
def predict_gaze_from_frame(model, frame):
    """Processa frame completo e retorna predição de gaze"""
    if model is None or frame is None:
        return None, None
    
    try:
        # Pré-processar frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = frame_rgb.astype(np.float32) / 255.0
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        frame_tensor = np.transpose(frame_resized, (2, 0, 1))
        frame_tensor = torch.from_numpy(frame_tensor).float().unsqueeze(0)
        
        # Predição
        with torch.no_grad():
            output = model(frame_tensor)
            gaze_x = output[0][0].item()
            gaze_y = output[0][1].item()
        
        return gaze_x, gaze_y
    except Exception as e:
        print(f"Erro na predição: {e}")
        return None, None

# Carregar modelo treinado
eye_model = load_trained_model() if PYTORCH_AVAILABLE else None

pyautogui.FAILSAFE = False
gaze = GazeTracking()

# safe sleep wrapper para evitar que interrupcoes em sleep quebrem o fluxo
def safe_sleep(sec):
	try:
		_time.sleep(sec)
	except Exception:
		# ignorar KeyboardInterrupt ou outras interrupcoes durante a espera
		pass

# Função para inicializar câmera de forma mais robusta
def init_camera():
    # Tentar múltiplos índices (se 0 falhar, tentar 1, 2, 3...)
    candidate_indices = [0, 1, 2, 3]  # Tentar até índice 3
    backends = []
    # Priorizar DSHOW (funciona bem), depois ANY
    if hasattr(cv2, 'CAP_DSHOW'):
        backends.append(('DSHOW', cv2.CAP_DSHOW))
    if hasattr(cv2, 'CAP_MSMF'):
        backends.append(('MSMF', cv2.CAP_MSMF))
    backends.append(('ANY', cv2.CAP_ANY))

    for idx in candidate_indices:
        for name, backend in backends:
            try:
                cam = cv2.VideoCapture(idx, backend)
            except Exception as e:
                try:
                    cam = cv2.VideoCapture(idx)
                except Exception as e2:
                    cam = None
                    continue

            if cam is None:
                continue

            try:
                if cam.isOpened():
                    # Tentar capturar 1 frame para validar
                    ret, test_frame = cam.read()
                    if ret and test_frame is not None:
                        # Configurar a câmera
                        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cam.set(cv2.CAP_PROP_FPS, 30)
                        print(f"✓ Camera funciona no índice {idx} com backend {name}")
                        return cam
                    else:
                        try:
                            cam.release()
                        except:
                            pass
                else:
                    try:
                        cam.release()
                    except:
                        pass
            except Exception as e:
                try:
                    cam.release()
                except:
                    pass

    # Nenhuma camera encontrada
    return None

cam = init_camera()
if cam is None:
    print("Erro: Nao conseguiu abrir a camera após multiplas tentativas.")
    print("Dicas:")
    print("1. Verifique se a camera nao esta sendo usada por outro programa")
    print("2. Tente fechar outros programas que possam estar usando a camera")
    print("3. Reinicie o computador se necessario")
    exit()

# Realiza a calibração com câmera já aberta
print("Iniciando calibragem...")
resultado_calibracao = calibrar_com_camera(cam)
if not resultado_calibracao:
    print("Calibracao falhou. Verifique o ambiente e tente novamente.")
    exit()

x_min, x_max, y_min, y_max = resultado_calibracao
print(f"Calibracao concluida: x_min={x_min}, x_max={x_max}, y_min={y_min}, y_max={y_max}")
print("Iniciando rastreamento...")

# Obtém as dimensões da tela
screen_w, screen_h = pyautogui.size()

# Inicializa deque para rastreamento suave
window_size = 15  # Aumentado para mais suavização
positions = collections.deque(maxlen=window_size)

# Funções para o cálculo da nova métrica
def calculate_distance(C, P):
    # Distância euclidiana correta
    return np.sqrt((P[0] - C[0])**2 + (P[1] - C[1])**2)

def calculate_v_red(C, P, D):
    dist = calculate_distance(C, P)
    return 2 * np.arctan(dist / (2 * D))

def calculate_v_deg(C, P, D):
    v_red = calculate_v_red(C, P, D)
    return (v_red / (2 * np.pi)) * 360

def calculate_accuracy(C, P_list, D):
    if not P_list:
        return 0.0
    v_deg_values = [calculate_v_deg(C, P, D) for P in P_list]
    return float(np.mean(v_deg_values))

# Parâmetro de distância (D) utilizado na métrica
D = 10  # Valor arbitrário para D

# Variáveis para suavização simples
prev_gaze_x = None
prev_gaze_y = None
smoothing_factor = 0.8  # Aumentado para mais suavização

# Função de suavização simples
def smooth_gaze(current_x, current_y, prev_x, prev_y, factor=0.7):
    if prev_x is None or prev_y is None:
        return current_x, current_y
    if current_x is None or current_y is None:
        return prev_x, prev_y
    
    smooth_x = factor * current_x + (1 - factor) * prev_x
    smooth_y = factor * current_y + (1 - factor) * prev_y
    return smooth_x, smooth_y

while True:
    ret, frame = cam.read()
    if not ret:
        print("Falha ao capturar frame da camera.")
        break

    gaze.refresh(frame)

    gaze_x = gaze.horizontal_ratio()
    gaze_y = gaze.vertical_ratio()

    annotated_frame = gaze.annotated_frame()

    if gaze_x is not None and gaze_y is not None:
        # Aplicar suavização simples
        smooth_x, smooth_y = smooth_gaze(gaze_x, gaze_y, prev_gaze_x, prev_gaze_y, smoothing_factor)
        prev_gaze_x, prev_gaze_y = smooth_x, smooth_y
        
        # Usar modelo treinado se disponível (predição a partir do frame)
        if eye_model is not None and getattr(eye_model, '_is_pretrained', False):
            model_gaze_x, model_gaze_y = predict_gaze_from_frame(eye_model, frame)
            if model_gaze_x is not None and model_gaze_y is not None:
                enhanced_x, enhanced_y = model_gaze_x, model_gaze_y
            else:
                enhanced_x, enhanced_y = smooth_x, smooth_y
        else:
            enhanced_x, enhanced_y = smooth_x, smooth_y
        
        positions.append((enhanced_x, enhanced_y))

        if len(positions) > 1:
            avg_x = np.mean([p[0] for p in positions])
            avg_y = np.mean([p[1] for p in positions])
        else:
            avg_x, avg_y = enhanced_x, enhanced_y

        # Normalização com clipping e zona morta
        normalized_x = (avg_x - x_min) / (x_max - x_min) if (x_max - x_min) != 0 else 0.5
        normalized_y = (avg_y - y_min) / (y_max - y_min) if (y_max - y_min) != 0 else 0.5
        
        # Aplicar clipping para evitar valores extremos
        normalized_x = max(0.0, min(1.0, normalized_x))
        normalized_y = max(0.0, min(1.0, normalized_y))
        
        # Zona morta no centro para reduzir tremulação
        dead_zone = 0.05
        if abs(normalized_x - 0.5) < dead_zone:
            normalized_x = 0.5
        if abs(normalized_y - 0.5) < dead_zone:
            normalized_y = 0.5
        
        # Reduzir sensibilidade nos extremos
        def ease_movement(value):
            if value < 0.1:
                return value * 0.5 + 0.05
            elif value > 0.9:
                return (value - 0.9) * 0.5 + 0.9
            else:
                return value
        
        normalized_x = ease_movement(normalized_x)
        normalized_y = ease_movement(normalized_y)
        
        # Adicionar margem na tela para evitar cantos
        margin_x = screen_w * 0.05  # 5% de margem
        margin_y = screen_h * 0.05  # 5% de margem
        
        screen_x = margin_x + normalized_x * (screen_w - 2 * margin_x)
        screen_y = margin_y + normalized_y * (screen_h - 2 * margin_y)
        
        # Movimento suavizado do mouse
        current_mouse_x, current_mouse_y = pyautogui.position()
        
        # Calcular a diferença
        diff_x = screen_x - current_mouse_x
        diff_y = screen_y - current_mouse_y
        
        # Aplicar threshold de movimento mínimo
        movement_threshold = 10
        if abs(diff_x) > movement_threshold or abs(diff_y) > movement_threshold:
            # Movimento gradual - não vai direto para a posição
            move_factor = 0.3  # Quão rápido o mouse se move (0.1 = muito lento, 1.0 = instantâneo)
            new_x = current_mouse_x + diff_x * move_factor
            new_y = current_mouse_y + diff_y * move_factor
            
            pyautogui.moveTo(new_x, new_y)

        accuracy = calculate_accuracy((0.5, 0.5), positions, D)
        cv2.putText(annotated_frame, f"Acuracia: {accuracy:.2f} graus", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Status do modelo
        if eye_model is not None and getattr(eye_model, '_is_pretrained', False):
            cv2.putText(annotated_frame, "Modelo: Treinado", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(annotated_frame, "Modelo: Nao Treinado", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Exibir frame anotado
    cv2.imshow("Rastreamento de Olhos", annotated_frame)

    # Sair ao pressionar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpeza ao sair
cam.release()
cv2.destroyAllWindows()