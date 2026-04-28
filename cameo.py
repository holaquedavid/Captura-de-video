"""
cameo.py
--------
Aplicación principal Cameo: captura de video en tiempo real con filtros.
Basado en los Capítulos 2 y 3 de "OpenCV Computer Vision with Python"
de Howse, Joshi y Beyeler.
Adaptado para Python 3 y OpenCV 4.x con orientación a objetos.

Uso
---
    python cameo.py

Controles de teclado
--------------------
  0   Sin filtro (imagen original)
  1   Mezcla de canales RC  (rojo-cian, estilo Technicolor)
  2   Mezcla de canales RGV (rojo-verde-valor)
  3   Mezcla de canales CMV (cian-magenta-valor)
  4   Curva Portra  (emulación Kodak Portra)
  5   Curva Provia  (emulación Fuji Provia)
  6   Curva Velvia  (emulación Fuji Velvia)
  7   Cross-processing
  8   Realce de bordes (strokeEdges)
  9   Enfoque (Sharpen)
  e   Detección de bordes (FindEdges)
  b   Desenfoque (Blur)
  m   Relieve (Emboss)
  ESPACIO  Captura una imagen  →  screenshot.png
  TAB      Inicia / detiene grabación  →  screencast.avi
  ESC      Cierra la aplicación
"""

import cv2
import filters
from managers import WindowManager, CaptureManager


class Cameo:
    """
    Aplicación de captura de video con filtros de imagen en tiempo real.

    Arquitectura
    ------------
    Cameo coordina dos gestores:
    - WindowManager : ventana de visualización + callbacks de teclado
    - CaptureManager: flujo de frames desde la cámara, escritura de archivos

    En cada iteración del bucle principal:
    1. enter_frame()  → sincroniza el siguiente frame de la cámara
    2. Aplica el filtro activo al frame
    3. exit_frame()   → muestra el frame (espejado) y escribe archivos si aplica
    4. process_events() → gestiona pulsaciones de teclado

    Atributos
    ---------
    _active_filter_key : str
        Clave del filtro activo (ver diccionario FILTER_NAMES).
    """

    # Nombre legible de cada filtro para mostrarlo en pantalla
    FILTER_NAMES = {
        '0': 'Sin filtro',
        '1': 'Channel Mix RC',
        '2': 'Channel Mix RGV',
        '3': 'Channel Mix CMV',
        '4': 'Curva Portra',
        '5': 'Curva Provia',
        '6': 'Curva Velvia',
        '7': 'Cross-Process',
        '8': 'Stroke Edges',
        '9': 'Sharpen',
        'e': 'Find Edges',
        'b': 'Blur',
        'm': 'Emboss',
    }

    def __init__(self):
        # --- Gestor de ventana y captura ---
        self._window_manager = WindowManager('Cameo', self.on_keypress)
        self._capture_manager = CaptureManager(
            cv2.VideoCapture(0),        # Cámara por defecto (índice 0)
            self._window_manager,
            should_mirror_preview=True  # Preview en espejo (estilo selfie)
        )

        # --- Instancias de filtros de curva / convolución ---
        # Se crean una vez para que las lookup tables se pre-calculen
        self._portra_filter     = filters.BGRPortraCurveFilter()
        self._provia_filter     = filters.BGRProviaCurveFilter()
        self._velvia_filter     = filters.BGRVelviaCurveFilter()
        self._cross_filter      = filters.BGRCrossProcessCurveFilter()
        self._sharpen_filter    = filters.SharpenFilter()
        self._find_edges_filter = filters.FindEdgesFilter()
        self._blur_filter       = filters.BlurFilter()
        self._emboss_filter     = filters.EmbossFilter()

        # Filtro activo al inicio: sin filtro
        self._active_filter_key = '0'

    # ------------------------------------------------------------------
    # Bucle principal
    # ------------------------------------------------------------------

    def run(self):
        """
        Inicia el bucle principal de la aplicación.

        El bucle continúa mientras la ventana esté abierta.
        En cada iteración captura un frame, aplica el filtro activo,
        lo muestra y procesa eventos de teclado.
        """
        self._window_manager.create_window()

        while self._window_manager.is_window_created:
            # 1. Capturar frame
            self._capture_manager.enter_frame()
            frame = self._capture_manager.frame

            if frame is not None:
                # 2. Aplicar filtro activo
                self._apply_active_filter(frame)

                # 3. Superponer nombre del filtro en el frame
                self._draw_filter_label(frame)

            # 4. Mostrar y (si aplica) escribir a archivo
            self._capture_manager.exit_frame()

            # 5. Procesar teclado
            self._window_manager.process_events()

    # ------------------------------------------------------------------
    # Aplicación de filtros
    # ------------------------------------------------------------------

    def _apply_active_filter(self, frame):
        """
        Aplica el filtro seleccionado al frame en el lugar (in-place).

        Parámetros
        ----------
        frame : numpy.ndarray  imagen BGR capturada de la cámara
        """
        key = self._active_filter_key

        if key == '0':
            pass  # Sin filtro: conservar imagen original

        elif key == '1':
            filters.recolorRC(frame, frame)

        elif key == '2':
            filters.recolorRGV(frame, frame)

        elif key == '3':
            filters.recolorCMV(frame, frame)

        elif key == '4':
            self._portra_filter.apply(frame, frame)

        elif key == '5':
            self._provia_filter.apply(frame, frame)

        elif key == '6':
            self._velvia_filter.apply(frame, frame)

        elif key == '7':
            self._cross_filter.apply(frame, frame)

        elif key == '8':
            filters.strokeEdges(frame, frame)

        elif key == '9':
            self._sharpen_filter.apply(frame, frame)

        elif key == 'e':
            self._find_edges_filter.apply(frame, frame)

        elif key == 'b':
            self._blur_filter.apply(frame, frame)

        elif key == 'm':
            self._emboss_filter.apply(frame, frame)

    def _draw_filter_label(self, frame):
        """
        Dibuja el nombre del filtro activo en la esquina superior izquierda.

        Parámetros
        ----------
        frame : numpy.ndarray  imagen BGR (se modifica in-place)
        """
        label = f"Filtro: {self.FILTER_NAMES.get(self._active_filter_key, '?')}"
        # Fondo semitransparente para legibilidad
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame,
                      (5, 5), (15 + text_w, 15 + text_h + baseline),
                      (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, label,
                    (10, 10 + text_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Callback de teclado
    # ------------------------------------------------------------------

    def on_keypress(self, keycode):
        """
        Maneja las pulsaciones de teclado.

        Controles
        ---------
        0-9     Selecciona filtro por número
        e       Filtro FindEdges
        b       Filtro Blur
        m       Filtro Emboss
        ESPACIO Guarda screenshot.png
        TAB     Inicia / detiene grabación screencast.avi
        ESC     Cierra la aplicación

        Parámetros
        ----------
        keycode : int  Código ASCII de la tecla pulsada
        """
        key_char = chr(keycode).lower()

        # --- Selección de filtro ---
        if key_char in self.FILTER_NAMES:
            self._active_filter_key = key_char
            print(f"[Cameo] Filtro activo: {self.FILTER_NAMES[key_char]}")

        # --- Captura de pantalla (ESPACIO = 32) ---
        elif keycode == 32:
            self._capture_manager.write_image('screenshot.png')
            print("[Cameo] Screenshot guardado: screenshot.png")

        # --- Iniciar / detener grabación (TAB = 9) ---
        elif keycode == 9:
            if not self._capture_manager.is_writing_video:
                self._capture_manager.start_writing_video('screencast.avi')
                print("[Cameo] Grabación iniciada: screencast.avi")
            else:
                self._capture_manager.stop_writing_video()
                print("[Cameo] Grabación detenida.")

        # --- Salir (ESC = 27) ---
        elif keycode == 27:
            self._window_manager.destroy_window()
            print("[Cameo] Aplicación cerrada.")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== Cameo – Captura de video con filtros ===")
    print("Controles:")
    for k, name in Cameo.FILTER_NAMES.items():
        print(f"  [{k}]  {name}")
    print("  [ESPACIO]  Screenshot")
    print("  [TAB]      Grabar / detener")
    print("  [ESC]      Salir")
    print()
    Cameo().run()
