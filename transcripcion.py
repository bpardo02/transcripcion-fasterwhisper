#!/usr/bin/env python3
"""
Transcriptor de audio a texto con faster-whisper (solo GPU / CUDA).

Instalación:
    pip install faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12

Uso:
    python transcribir.py audio.mp3
    python transcribir.py audio.mp3 -l es -f txt srt
    python transcribir.py audio.mp3 -l es -f jefferson   # notación de Jefferson
    python transcribir.py carpeta/ -f srt json
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _registrar_dlls_nvidia() -> None:
    """En Windows, registra las DLL de cuBLAS/cuDNN instaladas con pip
    (paquetes nvidia-*-cu12). Debe ejecutarse antes de importar ctranslate2."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for bin_dir in nvidia.glob("*/bin"):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


_registrar_dlls_nvidia()

import ctranslate2
from faster_whisper import WhisperModel, decode_audio

from jefferson import a_jefferson

EXTENSIONES = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac",
               ".wma", ".mp4", ".mkv", ".webm", ".mov"}


def check_cuda(compute_type: str) -> bool:
    """Verifica que CUDA esté disponible y que soporte el compute_type pedido."""
    n = ctranslate2.get_cuda_device_count()
    if n == 0:
        print("✖ CUDA no disponible: no se detectó ninguna GPU compatible.\n"
              "  - Verifica el driver NVIDIA (ejecuta: nvidia-smi)\n"
              "  - Instala: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12",
              file=sys.stderr)
        return False

    soportados = ctranslate2.get_supported_compute_types("cuda")
    if compute_type not in soportados and compute_type != "default":
        print(f"✖ Tu GPU no soporta '{compute_type}'. Soportados: {', '.join(sorted(soportados))}",
              file=sys.stderr)
        return False

    # Nombre y VRAM de la GPU (opcional, requiere nvidia-smi)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()
        detalle = " | ".join(out)
    except Exception:
        detalle = f"{n} GPU(s)"
    print(f"✔ CUDA OK: {detalle}")
    return True


def fmt_tiempo(segundos: float, sep: str = ",") -> str:
    ms = int(round(segundos * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def guardar(salida: Path, formatos: list[str], segmentos: list, info, audio=None) -> None:
    if "txt" in formatos:
        texto = "\n".join(s.text.strip() for s in segmentos)
        salida.with_suffix(".txt").write_text(texto + "\n", encoding="utf-8")

    if "jefferson" in formatos:
        texto = a_jefferson(segmentos, audio)
        (salida.parent / f"{salida.name}.jefferson.txt").write_text(texto, encoding="utf-8")
        print("  ℹ Jefferson automático: revisa a mano [ ], =, :::, hhh, (( )), subrayado.")

    if "srt" in formatos:
        bloques = [
            f"{i}\n{fmt_tiempo(s.start)} --> {fmt_tiempo(s.end)}\n{s.text.strip()}\n"
            for i, s in enumerate(segmentos, 1)
        ]
        salida.with_suffix(".srt").write_text("\n".join(bloques), encoding="utf-8")

    if "vtt" in formatos:
        bloques = [
            f"{fmt_tiempo(s.start, '.')} --> {fmt_tiempo(s.end, '.')}\n{s.text.strip()}\n"
            for s in segmentos
        ]
        salida.with_suffix(".vtt").write_text(
            "WEBVTT\n\n" + "\n".join(bloques), encoding="utf-8"
        )

    if "json" in formatos:
        datos = {
            "idioma": info.language,
            "probabilidad_idioma": round(info.language_probability, 3),
            "duracion": round(info.duration, 2),
            "segmentos": [
                {"inicio": round(s.start, 2), "fin": round(s.end, 2), "texto": s.text.strip()}
                for s in segmentos
            ],
        }
        salida.with_suffix(".json").write_text(
            json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def transcribir(modelo: WhisperModel, archivo: Path, args) -> None:
    print(f"\n▶ {archivo.name}")
    inicio = time.time()

    generador, info = modelo.transcribe(
        str(archivo),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=not args.sin_vad,
        word_timestamps="jefferson" in args.formato,
        task="translate" if args.traducir else "transcribe",
    )
    print(f"  Idioma: {info.language} ({info.language_probability:.0%}) · "
          f"Duración: {fmt_tiempo(info.duration)[:8]}")

    segmentos = []
    for seg in generador:  # es un generador: la transcripción ocurre aquí
        segmentos.append(seg)
        print(f"  [{fmt_tiempo(seg.start)[:8]}] {seg.text.strip()}")

    carpeta = Path(args.salida) if args.salida else archivo.parent
    carpeta.mkdir(parents=True, exist_ok=True)
    audio = decode_audio(str(archivo), sampling_rate=16000) if "jefferson" in args.formato else None
    guardar(carpeta / archivo.stem, args.formato, segmentos, info, audio)

    print(f"  ✔ Listo en {time.time() - inicio:.1f}s")


def main() -> int:
    p = argparse.ArgumentParser(description="Transcribe audio a texto con faster-whisper (CUDA)")
    p.add_argument("entrada", type=Path, help="Archivo de audio/video o carpeta")
    p.add_argument("-m", "--modelo", default="large-v3",
                   help="Modelo (default: large-v3, el más preciso)")
    p.add_argument("-l", "--language", default=None,
                   help="Código de idioma (es, en...). Si se omite, se autodetecta")
    p.add_argument("-f", "--formato", nargs="+", default=["txt"],
                   choices=["txt", "srt", "vtt", "json", "jefferson"], help="Formato(s) de salida")
    p.add_argument("-o", "--salida", help="Carpeta de salida (default: junto al audio)")
    p.add_argument("--compute-type", default="float16",
                   help="float16 (default) o int8_float16 para usar menos VRAM")
    p.add_argument("--beam-size", type=int, default=5,
                   help="Mayor = más preciso pero más lento (default: 5)")
    p.add_argument("--sin-vad", action="store_true", help="Desactiva el filtro de silencios")
    p.add_argument("--traducir", action="store_true", help="Traduce al inglés")
    args = p.parse_args()

    if not args.entrada.exists():
        print(f"Error: no existe {args.entrada}", file=sys.stderr)
        return 1

    if args.entrada.is_dir():
        archivos = sorted(f for f in args.entrada.iterdir() if f.suffix.lower() in EXTENSIONES)
    else:
        archivos = [args.entrada]

    if not archivos:
        print("No se encontraron archivos de audio.", file=sys.stderr)
        return 1

    if not check_cuda(args.compute_type):
        return 1

    print(f"Cargando modelo '{args.modelo}' en GPU (CUDA)...")
    try:
        modelo = WhisperModel(args.modelo, device="cuda", compute_type=args.compute_type)
    except Exception as e:
        print(f"Error al iniciar CUDA: {e}\n"
              "Verifica el driver NVIDIA y: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12",
              file=sys.stderr)
        return 1

    for archivo in archivos:
        try:
            transcribir(modelo, archivo, args)
        except Exception as e:
            print(f"  ✖ Error con {archivo.name}: {e}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())