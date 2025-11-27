import sys
import re
import pathlib
import argparse
import importlib
import importlib.util
try:
    # Python 3.8+
    import importlib.metadata as importlib_metadata
except Exception:
    import importlib_metadata
try:
    import pkg_resources
except Exception:
    pkg_resources = None
import cv2
import time

IMPORT_RE = re.compile(r'^\s*(?:from|import)\s+([a-zA-Z0-9_\.]+)')

def find_imported_packages(root_path):
    pkgs = set()
    root = pathlib.Path(root_path)
    for p in root.rglob('*.py'):
        if any(part in ('venv', '.venv', '__pycache__', 'site-packages', 'dist', 'build') for part in p.parts):
            continue
        try:
            text = p.read_text(encoding='utf-8')
        except Exception:
            continue
        for line in text.splitlines():
            m = IMPORT_RE.match(line)
            if not m:
                continue
            name = m.group(1).split('.')[0]
            if name and name != '__future__':
                pkgs.add(name)
    return sorted(pkgs)

def get_module_origin(name):
    try:
        spec = importlib.util.find_spec(name)
        if spec and getattr(spec, 'origin', None):
            return spec.origin
    except Exception:
        pass
    return None

def get_package_version(name):
    # tentar importlib.metadata (padrão)
    try:
        ver = importlib_metadata.version(name)
        return ver
    except Exception:
        pass
    # se importlib.metadata falhou, tentar importar módulo e checar __version__
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, '__version__', None)
        if ver:
            return ver
    except Exception:
        pass
    # tentar pkg_resources (nome do pacote pode diferir)
    if pkg_resources is not None:
        try:
            ver = pkg_resources.get_distribution(name).version
            return ver
        except Exception:
            pass
    return None

def is_local_module(name, project_root):
    origin = get_module_origin(name)
    if not origin:
        return False
    try:
        origin_path = pathlib.Path(origin).resolve()
        root = pathlib.Path(project_root).resolve()
        return root in origin_path.parents or origin_path == root
    except Exception:
        return False

def format_requirement(name, version):
    if version:
        return f"{name}=={version}"
    else:
        return f"{name} (version unknown)"

def available_backends():
    backends = []
    # Prioridade para backends úteis no Windows
    for name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY", "CAP_VFW"):
        if hasattr(cv2, name):
            backends.append((name, getattr(cv2, name)))
    return backends

def test_camera_index(idx, backend_const, timeout=2.0, frames=8):
    result = {"opened": False, "frames_captured": 0, "error": None}
    cap = None
    start = time.time()
    try:
        cap = cv2.VideoCapture(idx, backend_const)
    except Exception as e:
        result["error"] = f"VideoCapture construction error: {e}"
        return result
    if not cap or not cap.isOpened():
        # fallback: try without explicit backend
        try:
            if cap:
                cap.release()
            cap = cv2.VideoCapture(idx)
        except Exception as e:
            result["error"] = f"Fallback construction error: {e}"
            return result
        if not cap or not cap.isOpened():
            result["error"] = "isOpened() == False"
            try:
                if cap:
                    cap.release()
            except:
                pass
            return result

    result["opened"] = True
    # tentar capturar alguns frames
    captured = 0
    while captured < frames and (time.time() - start) < timeout:
        try:
            ret, frame = cap.read()
        except Exception as e:
            result["error"] = f"read() exception: {e}"
            break
        if not ret or frame is None:
            # pequena espera e continuar tentando
            time.sleep(0.05)
            continue
        captured += 1
        # salvar primeiro frame como amostra
        if captured == 1:
            result["sample_shape"] = frame.shape
            result["sample_bytes"] = frame.nbytes if hasattr(frame, "nbytes") else None
            result["sample_saved"] = None
        time.sleep(0.01)
    result["frames_captured"] = captured
    try:
        cap.release()
    except:
        pass
    return result

def run_tests(root=".", out="camera_report.txt", max_indices=3):
    root_p = pathlib.Path(root).resolve()
    out_p = root_p / out
    backends = available_backends()
    if not backends:
        backends = [("CAP_ANY", cv2.CAP_ANY)]
    report_lines = []
    report_lines.append(f"OpenCV version: {cv2.__version__}")
    report_lines.append("Detected backends to test: " + ", ".join(n for n,_ in backends))
    report_lines.append("Testing camera indices 0..{0}".format(max_indices))
    snapshots_dir = root_p / "camera_snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(0, max_indices+1):
        report_lines.append(f"\n=== Index {idx} ===")
        for name, const in backends:
            report_lines.append(f"Backend: {name}")
            res = test_camera_index(idx, const, timeout=2.0, frames=6)
            if res["opened"]:
                report_lines.append(f"  Opened: yes, frames captured: {res['frames_captured']}")
                if "sample_shape" in res:
                    report_lines.append(f"  Sample shape: {res['sample_shape']}, bytes: {res.get('sample_bytes')}")
                # tentar reabrir para salvar uma amostra em arquivo (se possível)
                try:
                    cap2 = cv2.VideoCapture(idx, const)
                    if cap2 and cap2.isOpened():
                        ret, frame = cap2.read()
                        if ret and frame is not None:
                            fname = snapshots_dir / f"idx{idx}_{name}.png"
                            cv2.imwrite(str(fname), frame)
                            report_lines.append(f"  Snapshot saved: {fname}")
                        cap2.release()
                except Exception as e:
                    report_lines.append(f"  Could not save snapshot: {e}")
            else:
                report_lines.append(f"  Opened: no, error: {res.get('error')}")
    # recomendações simples
    report_lines.append("\nRecomendacoes:")
    report_lines.append("- Se apenas alguns backends funcionarem, use o backend que funcionou (ex: cv2.VideoCapture(0, cv2.CAP_DSHOW)).")
    report_lines.append("- Verifique se outro programa nao esta usando a camera (Zoom, Teams, navegador).")
    report_lines.append("- Teste uma resolucao menor (configurar cv2.CAP_PROP_FRAME_WIDTH/HEIGHT) se a captura falhar.")
    report_lines.append("- Atualize drivers da camera e codecs (Media Foundation), reinicie o sistema.")
    report_lines.append("- Se nada abrir, tente conectar a camera em outra porta USB ou usar outra camera para isolar problema.")
    try:
        out_p.write_text("\n".join(report_lines), encoding="utf-8")
        print(f"Relatorio salvo em: {out_p}")
        print(f"Snapshots (se salvas) em: {snapshots_dir}")
    except Exception as e:
        print(f"Erro ao gravar relatorio: {e}")
    for line in report_lines:
        print(line)

def main():
    parser = argparse.ArgumentParser(description="Detecta pacotes importados e tenta identificar versões.")
    parser.add_argument("--root", "-r", default=".", help="Raiz do projeto (default: .)")
    parser.add_argument("--output", "-o", default="detected_requirements.txt", help="Arquivo de saída")
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve()
    pkgs = find_imported_packages(root)

    results = []
    for name in pkgs:
        if is_local_module(name, root):
            results.append(f"{name} (local module)")
            continue
        ver = get_package_version(name)
        results.append(format_requirement(name, ver))

    out_text = "\n".join(results)
    # gravar arquivo
    try:
        out_path = root / args.output
        out_path.write_text(out_text, encoding='utf-8')
        print(f"Detectado {len(results)} pacotes. Resultado salvo em: {out_path}")
    except Exception as e:
        print(f"Erro ao salvar arquivo: {e}")

    # imprimir no console
    for line in results:
        print(line)
    parser = argparse.ArgumentParser(description="Diagnostico rapido de camera/OpenCV (gera camera_report.txt).")
    parser.add_argument("--root", "-r", default=".", help="Pasta para salvar relatorio e snapshots")
    parser.add_argument("--out", "-o", default="camera_report.txt", help="Arquivo de relatorio")
    parser.add_argument("--max-index", "-m", type=int, default=2, help="Max index de camera a testar (default 2)")
    args = parser.parse_args()
    run_tests(root=args.root, out=args.out, max_indices=args.max_index)

if __name__ == "__main__":
    main()
