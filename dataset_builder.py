import cv2
import os
import json
import time
import pyautogui
import argparse
from pathlib import Path

def safe_sleep(sec):
    try:
        _time = __import__('time')
        _time.sleep(sec)
    except Exception:
        pass

def init_camera(backend_idx=700):  # 700 = cv2.CAP_DSHOW
    """Inicializa câmera no índice 0 com DSHOW (backend que funciona)"""
    try:
        cam = cv2.VideoCapture(0, backend_idx)
    except:
        cam = cv2.VideoCapture(0)
    
    if cam and cam.isOpened():
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_FPS, 30)
        print("Camera aberta com sucesso (índice 0, DSHOW)")
        return cam
    else:
        print("Erro ao abrir câmera")
        return None

def capture_dataset(output_dir="dataset", num_points=9, frames_per_point=30, auto_grid=True):
    """
    Captura dataset de eye-tracking:
    - Exibe pontos na tela (grid 3x3 ou manual)
    - Você olha para cada ponto
    - Salva frames com label de coordenada da tela
    
    Args:
        output_dir: pasta para salvar frames + metadata.json
        num_points: quantos pontos calibração (9=grid 3x3, 5=cruz)
        frames_per_point: frames a capturar por ponto
        auto_grid: se True, gera grid automático; se False, pede clique manual
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    cam = init_camera()
    if not cam:
        return False
    
    screen_w, screen_h = pyautogui.size()
    
    # Gerar pontos de calibração (grid 3x3 ou 5-point)
    if auto_grid and num_points == 9:
        # Grid 3x3
        xs = [screen_w * 0.25, screen_w * 0.5, screen_w * 0.75]
        ys = [screen_h * 0.25, screen_h * 0.5, screen_h * 0.75]
        points = [(x, y) for x in xs for y in ys]
    elif auto_grid and num_points == 5:
        # Padrão cruz
        points = [
            (screen_w * 0.5, screen_h * 0.5),   # centro
            (screen_w * 0.2, screen_h * 0.2),   # canto sup-esq
            (screen_w * 0.8, screen_h * 0.2),   # canto sup-dir
            (screen_w * 0.2, screen_h * 0.8),   # canto inf-esq
            (screen_w * 0.8, screen_h * 0.8),   # canto inf-dir
        ]
    else:
        # Manual: usuário clica
        print(f"Clique {num_points} pontos na tela (será usado para calibração)")
        points = []
        # simplificado: usar grid padrão mesmo
        xs = [screen_w * 0.25, screen_w * 0.5, screen_w * 0.75]
        ys = [screen_h * 0.25, screen_h * 0.5, screen_h * 0.75]
        points = [(x, y) for x in xs for y in ys][:num_points]
    
    metadata = {
        "screen_width": screen_w,
        "screen_height": screen_h,
        "total_frames": 0,
        "frames_per_point": frames_per_point,
        "points": points,
        "samples": []
    }
    
    frame_count = 0
    for pt_idx, (target_x, target_y) in enumerate(points):
        print(f"\nPonto {pt_idx + 1}/{len(points)}: ({target_x:.0f}, {target_y:.0f})")
        print(f"Olhe para o ponto vermelho na tela. Capturando {frames_per_point} frames...")
        
        # Desenhar ponto vermelho na tela (usando PIL ou OpenCV em janela separada)
        # Simplificado: apenas aviso no console
        print(f"Pressione qualquer tecla quando estiver pronto olhando para ({target_x:.0f}, {target_y:.0f})")
        
        captured_for_point = 0
        point_start = time.time()
        
        while captured_for_point < frames_per_point:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao capturar frame")
                continue
            
            # Salvar frame com label
            frame_filename = f"frame_{frame_count:06d}.png"
            frame_path = output_path / frame_filename
            cv2.imwrite(str(frame_path), frame)
            
            metadata["samples"].append({
                "frame_id": frame_count,
                "filename": frame_filename,
                "target_x": target_x,
                "target_y": target_y,
                "normalized_x": target_x / screen_w,
                "normalized_y": target_y / screen_h,
                "point_index": pt_idx
            })
            
            frame_count += 1
            captured_for_point += 1
            
            # Exibir feedback
            if captured_for_point % 10 == 0:
                print(f"  Capturados {captured_for_point}/{frames_per_point} frames...")
            
            time.sleep(0.03)  # ~30 FPS
        
        print(f"✓ Ponto {pt_idx + 1} concluído ({captured_for_point} frames)")
        safe_sleep(1)  # pausa antes próximo ponto
    
    # Salvar metadata
    metadata["total_frames"] = frame_count
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Dataset salvo em {output_path}")
    print(f"  Total frames: {frame_count}")
    print(f"  Metadata: {metadata_path}")
    
    cam.release()
    cv2.destroyAllWindows()
    return True

def main():
    parser = argparse.ArgumentParser(description="Captura dataset para eye-tracking")
    parser.add_argument("--output", "-o", default="dataset", help="Pasta de saída")
    parser.add_argument("--points", "-p", type=int, default=9, help="Número de pontos (9 ou 5)")
    parser.add_argument("--frames", "-f", type=int, default=30, help="Frames por ponto")
    args = parser.parse_args()
    
    success = capture_dataset(
        output_dir=args.output,
        num_points=args.points,
        frames_per_point=args.frames
    )
    
    if success:
        print("\nProximo passo: treinar modelo com este dataset")
    else:
        print("\nErro na captura")

if __name__ == "__main__":
    main()
