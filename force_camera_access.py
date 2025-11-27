"""
Tenta contornar problemas de acesso à câmera
"""
import cv2
import time
import os
import subprocess

print("Tentando liberar acesso à câmera...\n")

# 1. Verificar processos usando câmera
print("=== Processos que podem estar usando câmera ===")
try:
    result = subprocess.run(['tasklist'], capture_output=True, text=True)
    for line in result.stdout.split('\n'):
        if any(app in line for app in ['camera', 'zoom', 'teams', 'skype', 'facetime']):
            print(f"  ⚠️  {line}")
except Exception as e:
    print(f"  Erro ao listar processos: {e}")

print("\n=== Testando acesso sem especificar backend ===")

# 2. Testar acesso básico
for idx in range(0, 3):
    print(f"\nTentando índice {idx}:")
    try:
        # Sem backend específico
        cam = cv2.VideoCapture(idx)
        time.sleep(1)  # Dar tempo para inicializar
        
        if cam.isOpened():
            # Tentar ler
            for attempt in range(10):
                ret, frame = cam.read()
                if ret:
                    print(f"  ✓ Frame capturado! (shape: {frame.shape})")
                    cam.release()
                    print(f"\n✓ USE ÍNDICE {idx} no main.py")
                    exit(0)
                time.sleep(0.1)
            cam.release()
            print(f"  ✗ Abre mas não captura")
        else:
            print(f"  ✗ Não abre")
    except Exception as e:
        print(f"  ✗ Erro: {str(e)[:100]}")

print("\n✗ Nenhuma câmera funcionou")
print("\nRecomendações:")
print("1. Reinicie o computador")
print("2. Desconecte e reconecte a câmera")
print("3. Atualize drivers da câmera")
print("4. Feche Zoom, Teams, navegadores (que podem ter acesso exclusivo)")
print("5. Teste a câmera no app 'Câmera' do Windows")
