import cv2
import os
import time
import json
import argparse
import numpy as np
from pathlib import Path
from env.gazetracking.gaze_tracking import GazeTracking
import tkinter as tk

# safe sleep wrapper
def safe_sleep(sec):
    try:
        time.sleep(sec)
    except Exception:
        pass

def init_camera_robust(backend_idx=700):  # 700 = cv2.CAP_DSHOW
    """Inicializa câmera com DSHOW (backend que funciona)"""
    try:
        cam = cv2.VideoCapture(0, backend_idx)
    except Exception:
        cam = cv2.VideoCapture(0)
    
    if cam and cam.isOpened():
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_FPS, 30)
        print("✓ Camera aberta no indice 0 com DSHOW")
        return cam
    else:
        print("✗ Erro ao abrir camera")
        return None

def capture_dataset(output_folder="dataset_faces", duration_seconds=60, save_interval=1.0, mode="guided"):
    """
    Captura dataset com pontos em tela cheia e vídeo em janela normal.
    """
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    raw_folder = output_path / "raw_frames"
    raw_folder.mkdir(parents=True, exist_ok=True)
    
    # Verificar se já há dados
    metadata_path = output_path / "metadata.json"
    if metadata_path.exists():
        print(f"⚠️  Aviso: {metadata_path} já existe. Os dados serão sobrescritos.")
        response = input("Deseja continuar? (s/n): ").strip().lower()
        if response not in ['s', 'sim', 'y', 'yes']:
            print("Operação cancelada.")
            return False
    
    cam = init_camera_robust()
    if not cam:
        print("Erro: Não foi possível abrir a câmera.")
        return False
    
    gaze = GazeTracking()
    
    metadata = {
        "total_frames": 0,
        "frames": [],
        "capture_started": time.time(),
        "interval": save_interval,
        "resolution": {"width": 640, "height": 480},
        "mode": mode
    }
    
    last_capture_time = time.time()
    img_counter = 0
    start_time = time.time()
    
    # Gerar 9 pontos de calibração
    screen_w_cv = 640
    screen_h_cv = 480
    xs = [screen_w_cv * 0.2, screen_w_cv * 0.5, screen_w_cv * 0.8]
    ys = [screen_h_cv * 0.2, screen_h_cv * 0.5, screen_h_cv * 0.8]
    calibration_points = [(x, y) for x in xs for y in ys]
    point_idx = 0
    point_start_time = time.time()
    point_duration = 5 if mode == "guided" else 999
    
    # Obter resolução da tela
    root = tk.Tk()
    root.withdraw()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    root.destroy()
    
    # Converter pontos da câmera para resolução da tela
    screen_points = [
        (int(p[0] * screen_width / screen_w_cv), int(p[1] * screen_height / screen_h_cv))
        for p in calibration_points
    ]
    
    print(f"Iniciando captura de dataset em {output_folder}...")
    print(f"Modo: {mode.upper()}")
    print(f"Tela: {screen_width}x{screen_height}")
    if mode == "guided":
        print(f"  Siga os pontos vermelhos brilhantes com o olho (9 pontos, ~5s cada = ~45s total)")
    else:
        print(f"  Olhe para os pontos vermelhos com o olho (todos os pontos visíveis)")
    
    if duration_seconds > 0:
        print(f"Duracao maxima: {duration_seconds}s. Pressione 'q' para parar mais cedo.")
    else:
        print("Duracao: infinita. Pressione 'q' para parar.")
    
    # Criar janela fullscreen para pontos
    window_name_fullscreen = "Calibration Points - Press Q to exit"
    cv2.namedWindow(window_name_fullscreen, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(window_name_fullscreen, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Erro ao capturar frame.")
            break
        
        if frame is None or frame.dtype != 'uint8' or len(frame.shape) != 3 or frame.shape[2] != 3:
            print("Aviso: Frame inválido, pulando.")
            continue
        
        try:
            gaze.refresh(frame)
            gaze_x = gaze.horizontal_ratio()
            gaze_y = gaze.vertical_ratio()
            annotated_frame = gaze.annotated_frame()
        except Exception as e:
            print(f"Erro ao processar gaze: {e}, pulando frame.")
            continue
        
        # Criar frame fullscreen com pontos
        fullscreen_frame = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)
        
        # Desenhar todos os 9 pontos na tela cheia
        for i, (px, py) in enumerate(screen_points):
            if i == point_idx and mode == "guided":
                # Ponto ativo em vermelho brilhante
                cv2.circle(fullscreen_frame, (px, py), 40, (0, 0, 255), -1)
                cv2.circle(fullscreen_frame, (px, py), 45, (0, 0, 255), 3)
            else:
                # Outros pontos em vermelho fraco
                cv2.circle(fullscreen_frame, (px, py), 25, (0, 0, 100), -1)
        
        # Mostrar ponto ativo apenas em modo "guided"
        if mode == "guided":
            cv2.putText(fullscreen_frame, f"Ponto {point_idx + 1}/{len(calibration_points)}", 
                       (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        else:
            cv2.putText(fullscreen_frame, "Olhe para os pontos vermelhos", 
                       (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        
        cv2.imshow(window_name_fullscreen, fullscreen_frame)
        
        # Mostrar vídeo com gaze em janela normal
        cv2.imshow("Captura de Dataset - GazeTracking", annotated_frame)
        
        # Salvar frame raw + metadata a cada intervalo
        if time.time() - last_capture_time >= save_interval:
            frame_filename = f"frame_{img_counter:06d}.png"
            frame_path = raw_folder / frame_filename
            cv2.imwrite(str(frame_path), frame)
            
            frame_metadata = {
                "frame_id": img_counter,
                "filename": frame_filename,
                "gaze_x": float(gaze_x) if gaze_x is not None else None,
                "gaze_y": float(gaze_y) if gaze_y is not None else None,
                "timestamp": time.time() - start_time
            }
            if mode == "guided":
                frame_metadata["calibration_point"] = calibration_points[point_idx]
                frame_metadata["point_index"] = point_idx
            
            metadata["frames"].append(frame_metadata)
            
            gaze_str = f"({gaze_x:.3f}, {gaze_y:.3f})" if gaze_x is not None and gaze_y is not None else "(None, None)"
            print(f"[{img_counter}] Salvo: {frame_filename} | Gaze: {gaze_str}")
            img_counter += 1
            last_capture_time = time.time()
        
        # Avançar para próximo ponto se modo "guided"
        if mode == "guided":
            if time.time() - point_start_time >= point_duration:
                point_idx = (point_idx + 1) % len(calibration_points)
                point_start_time = time.time()
        
        # Verificar duração
        if duration_seconds > 0 and (time.time() - start_time) >= duration_seconds:
            print(f"\nTempo limite ({duration_seconds}s) atingido.")
            break
        
        # Tecla 'q' para parar
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nParada pelo usuário.")
            break
    
    # Salvar metadados
    metadata["total_frames"] = img_counter
    metadata["capture_duration"] = time.time() - start_time
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Limpeza
    cam.release()
    cv2.destroyAllWindows()
    
    print(f"\n✓ Captura finalizada!")
    print(f"  Total de frames: {img_counter}")
    print(f"  Duracao: {metadata['capture_duration']:.2f}s")
    print(f"  Pasta: {output_path}")
    print(f"  Frames raw: {raw_folder}")
    print(f"  Metadados: {metadata_path}")
    
    return True

def main():
    parser = argparse.ArgumentParser(
        description="Captura dataset de gaze para treino de modelo eye-tracking"
    )
    parser.add_argument(
        "--output", "-o",
        default="dataset_faces",
        help="Pasta para salvar frames e metadata (default: dataset_faces)"
    )
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=60,
        help="Duração em
    args = parser.parse_args()
    
    capture_dataset(
        output_folder=args.output,
        duration_seconds=args.duration,
        save_interval=args.interval,
        mode=args.mode
    )

if __name__ == "__main__":
    main()
