"""
Notación de Jefferson automática a partir de timestamps por palabra y audio.

Genera (según el PDF de convenciones):
    (0.8)        pausas cronometradas (>= PAUSA_MIN)
    (.)          micropausas
    >texto<      habla más rápida de lo habitual
    <texto>      habla más lenta de lo habitual
    °texto°      volumen bajo
    MAYÚSCULAS   volumen alto
    (x)          repetición inmediata de palabra (duda/tartamudeo)
    . ? ,        tomados de la puntuación de Whisper (aproximación)

NO se pueden detectar automáticamente (revisar a mano):
    [ ] solapamientos, = enlace entre turnos, ::: alargamientos, - cortes,
    subrayado, flechas de entonación, (hhh)/(.hhh), (( )), £ £, ( ) dudas.
"""

import re
from dataclasses import dataclass

import numpy as np

# ── Umbrales ajustables ──────────────────────────────────────────────────────
SR = 16000
PAUSA_MICRO = 0.10   # s: [PAUSA_MICRO, PAUSA_MIN) -> (.)
PAUSA_MIN = 0.20     # s: >= PAUSA_MIN -> (n.n)
RAPIDO = 1.30        # velocidad del tramo / mediana  -> >texto<
LENTO = 0.70         # velocidad del tramo / mediana  -> <texto>
DB_UMBRAL = 5.0      # dB sobre/bajo la mediana para marcar fuerte/bajo
MIN_RUN = 2          # palabras seguidas para marcar volumen
MIN_TRAMO = 3        # palabras mínimas para evaluar velocidad

_QUITAR = re.compile(r"[¿¡;:\"“”«»()…]")


@dataclass
class Pal:
    txt: str
    ini: float
    fin: float
    key: str = ""
    gap: float = 0.0          # silencio antes de la palabra (s)
    rel: float = 0.0          # dB respecto a la mediana
    pre: str = ""
    post: str = ""


def _limpiar(w: str) -> str:
    return _QUITAR.sub("", w).replace("!", ".").strip().lower()


def _medir_volumen(pals: list[Pal], audio: np.ndarray, sr: int) -> None:
    dbs = []
    for p in pals:
        tr = audio[int(p.ini * sr):int(p.fin * sr)]
        if len(tr) < sr * 0.03:
            dbs.append(np.nan)
            continue
        rms = float(np.sqrt(np.mean(tr.astype(np.float64) ** 2)))
        dbs.append(20 * np.log10(rms + 1e-9))
    validos = [d for d in dbs if not np.isnan(d)]
    med = float(np.median(validos)) if validos else 0.0
    for p, d in zip(pals, dbs):
        p.rel = 0.0 if np.isnan(d) else d - med


def _tramos(pals: list[Pal]) -> list[list[Pal]]:
    tramos, actual = [], []
    for p in pals:
        if actual and p.gap >= PAUSA_MIN:
            tramos.append(actual)
            actual = []
        actual.append(p)
    if actual:
        tramos.append(actual)
    return tramos


def _estado(p: Pal) -> str | None:
    if p.rel >= DB_UMBRAL:
        return "fuerte"
    if p.rel <= -DB_UMBRAL:
        return "bajo"
    return None


def _marcar_volumen(tramos: list[list[Pal]]) -> None:
    for t in tramos:
        i = 0
        while i < len(t):
            est = _estado(t[i])
            j = i
            while j + 1 < len(t) and _estado(t[j + 1]) == est:
                j += 1
            if est and j - i + 1 >= MIN_RUN:
                if est == "fuerte":
                    for p in t[i:j + 1]:
                        p.txt = p.txt.upper()
                else:
                    t[i].pre += "°"
                    t[j].post = "°" + t[j].post
            i = j + 1


def _marcar_velocidad(tramos: list[list[Pal]]) -> None:
    tasas = []
    for t in tramos:
        dur = t[-1].fin - t[0].ini
        if len(t) >= MIN_TRAMO and dur > 0:
            letras = sum(len(re.sub(r"\W", "", p.txt)) for p in t)
            tasas.append(letras / dur)
        else:
            tasas.append(None)
    validas = [x for x in tasas if x]
    if not validas:
        return
    med = float(np.median(validas))
    for t, r in zip(tramos, tasas):
        if r is None:
            continue
        rel = r / med
        if rel >= RAPIDO:
            ab, ce = ">", "<"
        elif rel <= LENTO:
            ab, ce = "<", ">"
        else:
            continue
        t[0].pre = ab + t[0].pre          # velocidad = marca exterior
        t[-1].post = t[-1].post + ce


def _gap_txt(gap: float) -> str:
    if gap >= PAUSA_MIN:
        return f"({gap:.1f})"
    if gap >= PAUSA_MICRO:
        return "(.)"
    return ""


def _render(linea: list[Pal]) -> str:
    partes, prev = [], None
    for p in linea:
        if prev is not None:
            g = _gap_txt(p.gap)
            if g:
                partes.append(g)
            if p.key and p.key == prev.key and p.gap < PAUSA_MIN:
                partes.append("(x)")
        partes.append(f"{p.pre}{p.txt}{p.post}")
        prev = p
    return " ".join(partes)


def a_jefferson(segmentos: list, audio: np.ndarray, sr: int = SR) -> str:
    """Convierte segmentos de faster-whisper (con word_timestamps=True) a Jefferson."""
    lineas: list[list[Pal]] = []
    for seg in segmentos:
        linea = []
        for w in (seg.words or []):
            t = _limpiar(w.word)
            if t:
                linea.append(Pal(t, w.start, w.end, key=re.sub(r"\W", "", t)))
        if linea:
            lineas.append(linea)
    if not lineas:
        return ""

    todas = [p for l in lineas for p in l]
    prev = None
    for p in todas:
        p.gap = max(0.0, p.ini - prev.fin) if prev else 0.0
        prev = p

    _medir_volumen(todas, audio, sr)
    tramos = _tramos(todas)
    _marcar_volumen(tramos)      # interior
    _marcar_velocidad(tramos)    # exterior

    textos = [_render(l) for l in lineas]
    for i in range(1, len(lineas)):          # pausa entre líneas al final de la anterior
        g = _gap_txt(lineas[i][0].gap)
        if g:
            textos[i - 1] += " " + g

    return "\n".join(f"{i:>3}  {t}" for i, t in enumerate(textos, 1)) + "\n"