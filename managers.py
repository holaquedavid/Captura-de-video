"""
managers.py
-----------
Abstracción orientada a objetos de la cámara y la ventana de OpenCV.
Basado en el Capítulo 2 de "OpenCV Computer Vision with Python" de Howse et al.
Adaptado para Python 3 y OpenCV 4.x.

Clases principales
------------------
CaptureManager : gestiona la captura de frames de cámara o video,
                 la estimación de FPS y la escritura a archivos.
WindowManager  : gestiona la ventana de visualización y los eventos
                 de teclado mediante callbacks.
"""

import cv2
import numpy
import time


class CaptureManager:
    """
    Gestiona un flujo de imágenes procedente de una cámara o archivo de video.

    Encapsula el ciclo enterFrame / exitFrame que debe llamarse en cada
    iteración del bucle principal.  Entre ambas llamadas, el atributo
    `frame` contiene la imagen actual del canal seleccionado.

    También puede:
    - Mostrar el frame en una ventana (si se asigna un WindowManager).
    - Guardar una imagen estática (writeImage).
    - Grabar video (startWritingVideo / stopWritingVideo).
    - Espejear el preview (shouldMirrorPreview).

    Parámetros del constructor
    --------------------------
    capture : cv2.VideoCapture
        Fuente de video (cámara o archivo).
    preview_window_manager : WindowManager, opcional
        Ventana donde se muestra el preview.
    should_mirror_preview : bool
        Si True, el preview se muestra en espejo (útil para selfie-cam).
    """

    def __init__(self, capture,
                 preview_window_manager=None,
                 should_mirror_preview=False):
        self.preview_window_manager = preview_window_manager
        self.should_mirror_preview = should_mirror_preview

        self._capture = capture
        self._channel = 0
        self._entered_frame = False
        self._frame = None

        # Escritura a archivo de imagen
        self._image_filename = None

        # Escritura a archivo de video
        self._video_filename = None
        self._video_encoding = None
        self._video_writer = None

        # Estimación de FPS
        self._start_time = None
        self._frames_elapsed = 0
        self._fps_estimate = None

    # ------------------------------------------------------------------
    # Propiedades públicas
    # ------------------------------------------------------------------

    @property
    def channel(self):
        """Canal activo (0 para cámaras normales; 1+ para cámaras multi-head)."""
        return self._channel

    @channel.setter
    def channel(self, value):
        if self._channel != value:
            self._channel = value
            self._frame = None   # Invalida el frame cacheado

    @property
    def frame(self):
        """
        Frame actual.  Se recupera con lazy-loading la primera vez que
        se accede tras enterFrame().
        """
        if self._entered_frame and self._frame is None:
            # retrieve() devuelve (retval, frame)
            _, self._frame = self._capture.retrieve()
        return self._frame

    @property
    def is_writing_image(self):
        """True si hay una imagen pendiente de guardar."""
        return self._image_filename is not None

    @property
    def is_writing_video(self):
        """True si la grabación de video está activa."""
        return self._video_filename is not None

    @property
    def fps_estimate(self):
        """Estimación actual de FPS (None hasta tener suficientes frames)."""
        return self._fps_estimate

    # ------------------------------------------------------------------
    # Ciclo principal
    # ------------------------------------------------------------------

    def enter_frame(self):
        """
        Captura (sincroniza) el siguiente frame de la fuente.

        Debe llamarse al inicio de cada iteración del bucle principal.
        Solo hace grab(); la decodificación se pospone hasta que se
        acceda a `frame` (lazy retrieval).
        """
        assert not self._entered_frame, (
            'enter_frame() llamado sin exitFrame() previo'
        )
        if self._capture is not None:
            self._entered_frame = self._capture.grab()

    def exit_frame(self):
        """
        Muestra el frame en la ventana, actualiza la estimación de FPS
        y escribe a archivos si se solicitó.

        Debe llamarse al final de cada iteración del bucle principal.
        """
        # Si no se pudo recuperar el frame, salir silenciosamente
        if self.frame is None:
            self._entered_frame = False
            return

        # --- Estimación de FPS ---
        if self._frames_elapsed == 0:
            self._start_time = time.time()
        else:
            elapsed = time.time() - self._start_time
            if elapsed > 0:
                self._fps_estimate = self._frames_elapsed / elapsed
        self._frames_elapsed += 1

        # --- Mostrar en ventana ---
        if self.preview_window_manager is not None:
            if self.should_mirror_preview:
                mirrored = numpy.fliplr(self._frame).copy()
                self.preview_window_manager.show(mirrored)
            else:
                self.preview_window_manager.show(self._frame)

        # --- Guardar imagen estática ---
        if self.is_writing_image:
            cv2.imwrite(self._image_filename, self._frame)
            self._image_filename = None

        # --- Guardar frame de video ---
        self._write_video_frame()

        # Liberar referencia al frame
        self._frame = None
        self._entered_frame = False

    # ------------------------------------------------------------------
    # Métodos de escritura a archivo
    # ------------------------------------------------------------------

    def write_image(self, filename):
        """
        Solicita guardar el próximo frame como imagen estática.

        Parámetros
        ----------
        filename : str
            Ruta del archivo de salida (p. ej. 'screenshot.png').
        """
        self._image_filename = filename

    def start_writing_video(
            self, filename,
            encoding=cv2.VideoWriter_fourcc(*'XVID')):
        """
        Inicia la grabación de video.

        Parámetros
        ----------
        filename : str
            Ruta del archivo de video (p. ej. 'screencast.avi').
        encoding : int
            FourCC del codec.  Por defecto XVID (ampliamente compatible).
        """
        self._video_filename = filename
        self._video_encoding = encoding

    def stop_writing_video(self):
        """Detiene la grabación de video y cierra el VideoWriter."""
        self._video_filename = None
        self._video_encoding = None
        self._video_writer = None

    def _write_video_frame(self):
        """
        Escribe el frame actual al VideoWriter si está activo.

        Crea el VideoWriter al primer frame, usando la FPS real de la
        cámara o (si no está disponible) la estimación calculada.
        Espera a tener al menos 20 frames para que la estimación sea fiable.
        """
        if not self.is_writing_video:
            return

        if self._video_writer is None:
            # Intentar obtener FPS de la fuente
            fps = self._capture.get(cv2.CAP_PROP_FPS)
            if fps <= 0.0:
                # FPS desconocido; esperar estimación estable
                if self._frames_elapsed < 20:
                    return
                fps = self._fps_estimate

            width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            size = (width, height)

            self._video_writer = cv2.VideoWriter(
                self._video_filename,
                self._video_encoding,
                fps, size
            )

        self._video_writer.write(self._frame)


# ---------------------------------------------------------------------------


class WindowManager:
    """
    Gestiona la ventana de visualización de OpenCV y los eventos de teclado.

    Encapsula las funciones namedWindow / imshow / destroyWindow / waitKey
    en una interfaz orientada a objetos.

    Parámetros del constructor
    --------------------------
    window_name : str
        Nombre de la ventana (también es su identificador en OpenCV).
    keypress_callback : callable(int) o None
        Función llamada cuando se presiona una tecla.
        Recibe el código ASCII de la tecla.
    """

    def __init__(self, window_name, keypress_callback=None):
        self.keypress_callback = keypress_callback
        self._window_name = window_name
        self._is_window_created = False

    # ------------------------------------------------------------------
    # Propiedades
    # ------------------------------------------------------------------

    @property
    def is_window_created(self):
        """True si la ventana está abierta."""
        return self._is_window_created

    # ------------------------------------------------------------------
    # Métodos públicos
    # ------------------------------------------------------------------

    def create_window(self):
        """Crea la ventana de OpenCV."""
        try:
            cv2.namedWindow(self._window_name)
        except cv2.error as exc:
            raise RuntimeError(
                'OpenCV no tiene soporte GUI en esta instalación. '
                'Instale un paquete de OpenCV con GUI (por ejemplo, ' 
                '`pip install --upgrade --force-reinstall opencv-python`) ' 
                'o use un entorno con soporte de ventana nativo.'
            ) from exc
        self._is_window_created = True

    def show(self, frame):
        """
        Muestra un frame en la ventana.

        Parámetros
        ----------
        frame : numpy.ndarray  imagen BGR
        """
        cv2.imshow(self._window_name, frame)

    def destroy_window(self):
        """Cierra y destruye la ventana."""
        cv2.destroyWindow(self._window_name)
        self._is_window_created = False

    def process_events(self):
        """
        Procesa eventos pendientes (teclado).

        Llama a waitKey(1) — espera 1 ms — y si se pulsó una tecla
        invoca el keypress_callback con su código ASCII.
        Debe llamarse en cada iteración del bucle principal.
        """
        keycode = cv2.waitKey(1)
        if self.keypress_callback is not None and keycode != -1:
            # Descartar bits adicionales (p. ej. de GTK en Linux)
            keycode &= 0xFF
            self.keypress_callback(keycode)
