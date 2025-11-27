import cv2
import time

print("Testando câmeras disponíveis...\n")

# Testar múltiplos índices
for idx in range(0, 5):
    print(f"=== Índice {idx} ===")
    
    # Testar diferentes backends
    backends = []
    if hasattr(cv2, 'CAP_DSHOW'):
        backends.append(('DSHOW', cv2.CAP_DSHOW))
    if hasattr(cv2, 'CAP_MSMF'):
        backends.append(('MSMF', cv2.CAP_MSMF))
    if hasattr(cv2, 'CAP_ANY'):
        backends.append(('ANY', cv2.CAP_ANY))
    
    for name, backend in backends:
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"  ✓ {name}: FUNCIONA! (frame shape: {frame.shape})")
                else:
                    print(f"  ✗ {name}: abre mas não captura")
                cap.release()
            else:
                print(f"  ✗ {name}: não abre")
        except Exception as e:
            print(f"  ✗ {name}: erro {str(e)[:50]}")
    
    time.sleep(0.5)

print("\n✓ Teste concluído. Use o índice e backend que funcionou acima.")
