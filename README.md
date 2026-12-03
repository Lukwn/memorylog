# memorylog

Registro local de actividad para Windows 11. Se ejecuta en segundo plano, guarda qué
aplicación y ventana tienes en primer plano, los periodos de inactividad o bloqueo,
capturas de pantalla periódicas y la transcripción del audio que suena en el equipo, y lo
pone a disposición de Claude mediante un servidor MCP y un fichero Markdown por día.

- **Todo es local.** La app no llama a ninguna API de IA, no tiene telemetría y no abre
  puertos. La transcripción se hace en tu equipo con Whisper. La única conexión de red es
  la descarga del modelo, que se lanza a mano (`memorylog audio download-model`). Claude
  solo consulta los datos cuando tú se lo pides.
- **Los logs no contienen títulos de ventana** ni texto capturado o transcrito.
- **Exclusiones**: de las ventanas excluidas no se guarda nada (ni título, ni imagen, ni
  texto), solo un hueco "actividad excluida" con su duración. El audio que emite una
  aplicación excluida también se descarta.

Estado: **fase 3 completada**: ventana activa, capturas con OCR, audio transcrito,
servidor MCP, Markdown diario e interfaz web local. La fase 4 (extras) queda pendiente de
confirmación.

## Requisitos e instalación

- Windows 10/11 (x64). No hace falta instalar Python: uv lo descarga si no lo encuentra.
- Para el texto de pantalla, un idioma de OCR de Windows (Configuración → Hora e idioma →
  Idioma → tu idioma → Opciones → Reconocimiento óptico de caracteres). Suele venir ya
  instalado con el idioma del sistema. Sin él, el OCR se desactiva solo y avisa en la
  bandeja.
- Para el micrófono: Configuración → Privacidad → Micrófono → «Permitir que las
  aplicaciones de escritorio accedan al micrófono».

En un equipo nuevo:

```powershell
winget install --id astral-sh.uv -e          # 1. uv (reabre la terminal después)
git clone <url-del-repositorio> C:\Git\memorylog
cd C:\Git\memorylog
uv sync                                      # 2. dependencias (~330 MB)
uv run memorylog audio download-model        # 3. modelo de Whisper (~485 MB, pide confirmación)
uv run memorylog shortcut on                 # 4. «memorylog» en el menú Inicio
uv run memorylog autostart on                # 5. (opcional) arrancar al iniciar sesión
claude mcp add --scope user memorylog -- C:\Git\memorylog\.venv\Scripts\python.exe -m memorylog mcp
```

Si lo clonas en otra carpeta, ajusta la ruta del último comando y vuelve a ejecutar los
pasos 4 y 5, porque guardan la ruta del `.venv`. Sin el modelo, memorylog funciona igual
pero con el audio desactivado, y lo avisa en la bandeja.

**Llevarte tus datos y ajustes de un equipo a otro** (con memorylog cerrado en el
original):

| Qué | Dónde |
|---|---|
| Configuración (vocabulario, exclusiones, ajustes) | `%APPDATA%\memorylog\config.toml` |
| Historial (actividad, transcripciones, OCR, capturas) y modelo | `%LOCALAPPDATA%\memorylog\` |

Sin servidor Git, el código se puede llevar en un solo fichero:
`git bundle create memorylog.bundle --all`, y en el destino
`git clone memorylog.bundle C:\Git\memorylog`.

## Uso

```powershell
uv run memorylog daemon          # colector con icono en la bandeja
uv run memorylog timeline        # línea de tiempo de hoy en la consola (--all para día completo)
uv run memorylog export          # regenera el Markdown de hoy
uv run memorylog ui              # interfaz web (también desde la bandeja)
uv run memorylog ui-hosts install  # solo para un host_name que no sea *.localhost (UAC)
uv run memorylog ocr status      # estado del OCR de las capturas
uv run memorylog doctor          # diagnóstico (config, BD, OCR, audio, disco)
uv run memorylog db stats        # filas por tabla y uso de disco (o `db vacuum` para compactar)
uv run memorylog purge --help    # borrado retroactivo filtrado (simulación por defecto; `--apply` borra)
uv run memorylog mcp-config      # fragmentos MCP listos para Claude Code, Claude Desktop y Antigravity
uv run memorylog config-path     # dónde está config.toml
```

**Los cambios en `config.toml` se aplican solos.** El daemon revisa el fichero cada 10 s
con **recarga granular**: exclusiones, capturas, timeline, exportación y retención se
aplican en caliente sin cortar sesiones ni reiniciar Whisper; solo se reinician audio, OCR
o el atajo si cambias su sección concreta. Si el cambio no es válido, mantiene la
configuración anterior y te indica qué campo falla. Cambiar `data_dir` sí requiere reiniciar.

`memorylog daemon` no escribe nada en la consola (todo va a `logs\daemon.log`) y la
deja ocupada mientras funciona. Para pararlo: **Salir** en el icono, o `Ctrl+C` en la
consola. Ambos cierran la sesión en curso y regeneran el Markdown. Solo puede haber un
daemon por carpeta de datos.

Al arrancar por primera vez se crea `%APPDATA%\memorylog\config.toml` con valores por
defecto comentados.

### Icono de la bandeja

- **Verde con punto blanco**: grabando.
- **Morado**: grabando durante una reunión activa (micrófono abierto).
- **Gris con dos barras**: en pausa. No se lee la ventana activa, no se hacen capturas y
  se **liberan el micrófono y el audio del sistema**, así que Windows deja de mostrar el
  micrófono en uso. Al reanudar se vuelven a abrir. Lo mismo ocurre con el equipo
  bloqueado. La pausa queda registrada como `[en pausa]`.

Menú: *Abrir interfaz* (también con doble clic en el icono), *Pausar* (`15 minutos`,
`30 minutos`, `1 hora`, `Hasta reanudar`, con reanudación automática en las pausas con
temporizador) / *Reanudar captura*, *Exportar Markdown ahora*, *Arrancar con Windows*,
*Abrir carpeta de datos*, *Abrir configuración* y *Salir*. Las pausas, reanudaciones y
exportaciones manuales muestran una breve notificación en la bandeja.

**Atajo global de pausa**: `Ctrl+Alt+Shift+P` por defecto (`[hotkey] pause`). Se valida
al guardar `config.toml`; si otra aplicación ya lo usa, se muestra un aviso en la bandeja.

### Qué se registra

- **Sesiones de ventana**: una fila por cada tramo continuo con la misma aplicación y el
  mismo título, no una por muestreo. El muestreo es cada 2 s.
- **Inactividad**: sin teclado ni ratón durante `idle_threshold_s` (180 s por defecto). El
  tramo inactivo empieza en la última pulsación real, no cuando se supera el umbral, y
  aparece como `[inactivo]` en el timeline, en `get_pending`, en el Markdown y en la
  interfaz.
- **Bloqueo** (Win+L): se registra como `[bloqueado]`.
- **Capturas**: cada 30 s, solo del monitor donde está la ventana activa (o de todos, con
  `monitors = "all"`). Se reducen a 1280 px de ancho, se guardan en JPEG con calidad 70 y
  solo si difieren de la anterior (hash perceptual). No se hacen capturas con el equipo
  inactivo, bloqueado, en pausa o con una ventana excluida.
  Además del intervalo, se hace una captura cuando **cambia la ventana activa** o cuando la
  **mueves o redimensionas** (`on_window_change`). Se espera 1,5 s a que la ventana termine
  de dibujarse y se respeta una separación mínima de `min_gap_s` (3 s). Así cada ventana
  queda capturada justo después de confirmarse en primer plano.

### Exclusiones

En `config.toml`:

```toml
[exclusions]
processes = ["KeePassXC.exe", "1Password.exe"]
title_patterns = ["(?i)banca online|bbva|santander", "(?i)inprivate|incógnito"]
```

`processes` compara nombres de ejecutable sin distinguir mayúsculas. `title_patterns` son
expresiones regulares de Python. Justo antes de guardar una captura se vuelve a comprobar
la ventana, para no capturar una ventana excluida que aparezca en ese instante.

Para el audio cuenta solo `processes`: se descarta el trozo de audio en el que haya
sonado una aplicación excluida. Tener delante una ventana excluida no detiene la
transcripción del audio de otras aplicaciones.

**Sin capturas** (`screen_processes`, `screen_title_patterns`): un nivel intermedio,
pensado para chats como Teams. Se cuenta el tiempo con el nombre de la aplicación
(`ms-teams.exe 1h20m`), pero **no se guarda el título de la ventana** (que revelaría
nombres y avances de mensajes), **ni capturas, ni OCR**. El audio no cambia: las
llamadas se siguen transcribiendo y siguen abriendo el micrófono.

```toml
screen_processes = ["ms-teams.exe"]   # Teams nuevo; el clásico era "Teams.exe"
```

### Audio

- **Qué se captura**: el audio que suena en el dispositivo de salida por defecto
  (loopback WASAPI). El micrófono es opcional y está desactivado (`capture_mic`). Se
  captura también con el equipo inactivo (reuniones o vídeos sin tocar el teclado), pero
  nunca bloqueado ni en pausa.
- **Cómo**: el silencio se descarta en el momento. El audio con sonido se corta en trozos
  de hasta 30 s por los silencios y se guarda temporalmente en `audio_spool\`. Un proceso
  aparte, con prioridad baja, lo transcribe con faster-whisper (modelo `small`, CPU int8).
  Su filtro de voz (Silero VAD) quita la música y el ruido. Al terminar, el daemon guarda
  el texto y **borra el audio** (o lo archiva si `keep_raw_audio = true`).
- **Micrófono solo en reuniones** (`mic_mode = "meetings"`, por defecto). El micrófono se
  abre solo cuando detecta una reunión y se cierra 20 s después de que acabe
  (`meeting_grace_s`). Fuera de reuniones queda cerrado: ni ruido de conversaciones de la
  oficina, ni icono de micrófono en uso. El audio del sistema se sigue transcribiendo
  siempre.
  Hay reunión cuando una app de `meeting_apps` (Teams, Zoom, Webex, Skype, Slack) está
  usando el micrófono, según el mismo registro de Windows que enciende el icono del
  micrófono; estas apps lo mantienen abierto toda la llamada, aunque estés silenciado.
  También cuenta un navegador que usa el micrófono con una ventana cuyo título encaja con
  `meeting_title_patterns` (Meet, Zoom, Teams web…). Comprobarlo cuesta 1–2 ms cada 2 s.
  Limitación: en reuniones web, la pestaña de la reunión tiene que ser la visible de su
  ventana del navegador. Con `mic_mode = "always"`, el micrófono vuelve a estar siempre
  abierto. La página Estado muestra si el micrófono está abierto y por qué reunión.
- **Ruido de fondo del micrófono**: un micrófono siempre capta ruido de sala, así que para él «sonido»
  significa superar claramente su propio ruido de fondo, medido de forma continua:
  `mic_noise_factor` veces, 3 por defecto, con un tope que nunca deja fuera la voz
  normal. Sin esto, el ruido de fondo se transcribía cada 30 s sin parar. El audio del
  sistema usa el umbral fijo `silence_rms`, porque en silencio no envía nada.
- **Idioma**: detección automática por trozo (`language = "auto"`) o uno fijo (`"es"`).
  En automático solo se aceptan los idiomas de `languages` (`["es", "en"]`). Si Whisper
  detecta otro, que en ruido suele ser alemán con frases inventadas, se transcribe con el
  más probable de esa lista. No tiene coste extra, porque el idioma se detecta antes de
  decodificar.
- **Vocabulario propio** (`vocabulary`): siglas, productos y nombres que Whisper escribiría
  mal se le pasan como pista (`hotwords`). Caben unos 60 términos (223 tokens). En una
  prueba con siglas y nombres de producto, 5 de 7 términos que antes salían mal (siglas
  partidas, palabras inventadas) pasaron a escribirse bien. Cuesta un 20 % más de tiempo
  de transcripción. Se edita en Ajustes, un término por línea.
- **Eco micrófono/sistema**: en reuniones híbridas, la voz de quien está en remoto entra
  por Teams (audio del sistema) y también por los altavoces de la sala al micrófono. Si un
  segmento del micrófono coincide en un 60 % o más de sus palabras con uno del sistema en
  ±3 s (`echo_window_s`), se queda solo el del sistema, que es más limpio y está atribuido
  a la aplicación.
- **Qué aplicación sonaba**: se mide el nivel de cada sesión de audio de Windows (pycaw)
  y se anota la que más sonó. En Windows 11 también puedes usar `loopback_mode`
  (`"exclude"` con `loopback_processes = ["League of Legends.exe"]`, o `"include"` con
  `["Discord.exe"]`) para excluir el audio de un juego o capturar solo una app concreta
  mediante WASAPI Process Loopback.
- **Batería, afinidad híbrida y vigilancia del worker**: en portátil con batería,
  `battery_mode` (`"throttle"` por defecto, `"pause"` o `"full"`) reduce los hilos a
  `battery_cpu_threads` o difiere la transcripción sin dejar de capturar; `cpu_affinity`
  (`"auto"`, `"efficiency"` o `"performance"`) permite fijar el worker a E-cores o P-cores
  en CPUs híbridas; `max_spool_mb` (500 MB) acota el disco de `audio_spool\`; `worker_stall_s`
  (300 s) reinicia el worker si queda bloqueado; y `echo_prefilter` descarta el eco acústico
  puro del micrófono antes de transcribirlo.
- **Robustez**: los trozos pendientes sobreviven a reinicios. Si cambias de auriculares a
  altavoces, la captura se reabre sola en unos 5 s. El proceso de transcripción se cierra
  a los 5 minutos sin trabajo para liberar memoria.
- **Filtro de alucinaciones**: se descartan frases típicas de Whisper sobre silencio o
  música ("Subtítulos realizados por la comunidad de Amara.org", "Gracias por ver"…) y
  los segmentos con poca probabilidad de ser voz.

```powershell
uv run memorylog audio status                                                  # modelo y cola pendiente
uv run memorylog audio benchmark grabacion.wav                                 # velocidad (WAV PCM 16-bit)
uv run memorylog audio benchmark grabacion.wav --model large-v3-turbo --threads 6
uv run memorylog audio benchmark grabacion.wav --device cuda --compute-type float32
```

### Identificación de voces (`[speakers]`)

Opcionalmente, tras transcribir cualquier audio del sistema (Discord, YouTube, juegos, reuniones…),
`audio-worker` puede extraer un vector de voz (embedding ONNX local con `onnxruntime`) por cada
segmento de al menos `min_segment_s` (0,8 s) y compararlo con los perfiles registrados:

- **Descarga explícita**: `uv run memorylog speakers download-model` (~26 MB, `wespeaker-resnet34-lm`
  por defecto en `models\speakers\`). Sin él, la transcripción funciona igual sin vectores.
- **Etiquetado sin guardar WAVs largos**: el vector (~1 KB) se guarda en `audio_segments.embedding`, así
  que puedes identificar o corregir voces a posteriori desde la interfaz web (**Día → Transcripción**,
  **Reuniones** o **Voces**), guardar ese vector como muestra de la persona y re-identificar el resto
  del historial con `reidentify`. Además, `clip_cache_hours` (48 h, tope `clip_cache_max_mb` = 50 MB)
  conserva breves fragmentos reproducibles (**▶**) en `voice_clips\` que se purgan automáticamente.
- **Voces sin perfil y conversaciones rápidas**: en **Reuniones** y `get_meeting_transcript`, los
  tramos sin identificar se agrupan como `Voz 1`, `Voz 2`…, se dividen segmentos largos con cambio
  de voz y se heredan intervenciones cortas entre el mismo interlocutor. Usa `speakers check`
  (o el aviso de **Voces**) para detectar perfiles solapados y fusionarlos.

```powershell
uv run memorylog speakers download-model          # descarga el modelo ONNX de voces (~26 MB)
uv run memorylog speakers status                  # estado del modelo, perfiles y segmentos con vector
uv run memorylog speakers list                    # lista los perfiles guardados
uv run memorylog speakers check                   # detecta perfiles muy parecidos o duplicados
uv run memorylog speakers enroll Carlos clip.wav  # registra o refuerza un perfil desde WAV (16-bit)
uv run memorylog speakers reidentify [--all]      # re-identifica segmentos guardados
```

### Búsqueda semántica local (`[semantic]`)

Además de la búsqueda exacta por palabras (FTS5), puedes activar vectores de texto locales
(`Xenova/multilingual-e5-small` en ONNX, ~135 MB) para buscar por significado o sinónimos
en transcripciones y notas de reuniones desde **Buscar**, la CLI o MCP (`mode="semantic"` / `"hybrid"`):

```powershell
uv run memorylog search download-model            # descarga el modelo ONNX multilingüe (~135 MB)
uv run memorylog search index                     # indexa audios y notas de reuniones en SQLite (v8)
uv run memorylog search status                    # estado del modelo e índice vectorial
uv run memorylog search query "timeout conexión"  # prueba una consulta híbrida
```

### Texto de pantalla (OCR)

Cada captura nueva que se guarda (ya deduplicada) pasa por el **OCR integrado de Windows**
(`Windows.Media.Ocr`): no hay modelos ni descargas, y usa el idioma de tu perfil (es-ES).
Se hace en un hilo del daemon con prioridad baja y tarda unos 190 ms por captura.

- El texto se guarda en la base de datos y en el índice de búsqueda, y **se conserva
  aunque la imagen se purgue**.
- Si el texto se parece en al menos un 90 % (`[ocr] similarity`, por líneas) al de la
  captura anterior del mismo monitor, se marca como repetido y no se guarda otra vez. Así,
  una página que no cambia salvo el reloj no llena la base de datos.
- Las capturas anteriores a la fase 3 no se procesan.
- `memorylog ocr status` muestra cuántas hay procesadas, pendientes, repetidas, con
  imagen ya borrada o con error.

### Interfaz web

La interfaz está **siempre activa** en **<http://memorylog.localhost>**: el colector la
arranca en un proceso aparte, la vuelve a lanzar si se cae y la cierra al salir. Escucha
**solo en `127.0.0.1`** (puerto 80), así que no es accesible desde la red.

Los nombres `*.localhost` apuntan siempre al propio equipo (Windows y los navegadores
los resuelven solos), así que no hace falta tocar nada ni tener permisos de administrador.
Si prefieres otro nombre (p. ej. `memorylog.local`), cámbialo en `[ui] host_name` y
añádelo al archivo `hosts` con `memorylog ui-hosts install` (pide permiso de administrador).

La primera vez en cada navegador entra desde la bandeja → **Abrir interfaz** (o
`memorylog ui`): el enlace lleva un token que se guarda como cookie durante 400 días, y a
partir de ahí basta con el marcador. Si el navegador la toma como una búsqueda, escribe
`memorylog.localhost/` (con la barra) o `http://memorylog.localhost`.

`[ui]` en `config.toml`: `always_on` (con `false` vuelve al modo bajo demanda, que se cierra
tras `idle_exit_min` minutos sin uso), `port` (si está ocupado usa uno libre; `0` =
aleatorio) y `host_name` (vacío = solo `127.0.0.1`). Para revocar el acceso de todos los
navegadores, borra `ui_secret` de la carpeta de datos y reinicia memorylog.

- **Día**: se encuadra solo en tu **jornada** (de la primera a la última actividad real,
  sin el bloqueo nocturno), con botones para Mañana, Tarde, Última hora y Día completo.
  Filas alineadas en el mismo eje:
  - **Foco**, por tramos de 5 minutos: foco (pocos cambios de ventana y una aplicación
    principal), cambios frecuentes, reunión, inactivo o bloqueado.
  - **Reuniones**: las llamadas detectadas, con su aplicación y duración, como banda
    que cruza todo el gráfico.
  - **Una fila por aplicación**, las 7 más usadas del día con su total, más "Otras". Los
    colores son fijos y bien distintos.
  - **Audio y capturas**.

  Debajo hay un **histograma por horas** con el tiempo de cada aplicación y la lista de
  **bloques de trabajo**: actividad entre pausas de más de 2 minutos, con sus
  aplicaciones y títulos principales, desplegable para ver el detalle.

  Al pasar el ratón aparece una ficha con la aplicación, el título, la duración y la
  miniatura de la captura. Puedes ampliar con la rueda o arrastrando, y usar el teclado:
  ←/→ cambian de día, +/− hacen zoom y Esc vuelve a la jornada. Al hacer clic en un
  instante se ven la captura, su texto OCR, la ventana y el audio de ese momento.
- **Reuniones**: listado dedicado de llamadas detectadas con filtro por fechas,
  transcripción completa agrupada por interlocutor, capturas de la llamada, edición local
  de **título** y **notas** y botón **Copiar Markdown**.
- **Semana**: una fila por día en bloques de 5 minutos, coloreados por la aplicación
  dominante, con las reuniones marcadas y el tiempo activo de cada día. Al hacer clic en
  un día se abre su vista Día.
- **Buscar**: en títulos, audio, reuniones y texto de pantalla, con modo (`Exacta (FTS)`,
  `Semántica`, `Híbrida`), filtro por tipo, aplicación y **persona**, ordenación
  (`Recientes` / `Relevancia`), atajos de fecha, agrupación `×N` y paginación.
  Cada resultado lleva a ese instante en la vista Día o a la reunión correspondiente.
- **Estado**: actividad del colector, reunión en curso, cola de audio y OCR, y desglose de
  uso de disco.
- **Ajustes**: formulario con descripciones en español, selectores de modelos/idiomas
  locales y sección plegable *Opciones avanzadas*. Guarda en `config.toml` **conservando
  tus comentarios**, valida antes de escribir, y el daemon lo aplica en unos 10 s.

Seguridad, pensada frente a otros programas del equipo y páginas web abiertas en el
navegador:
- La URL que abre la bandeja lleva un token aleatorio, que pasa a una cookie `HttpOnly` y
  `SameSite=Strict`. Sin ella, todo devuelve 401.
- Se comprueba la cabecera `Host` (protección frente a DNS rebinding).
- Los cambios exigen un token CSRF.
- Una CSP estricta impide scripts en línea y recursos externos. No se usa ningún CDN: todo
  se sirve en local.

**GPU**: por defecto se usa la CPU (`int8`), que en equipos sin GPU NVIDIA (como portátiles
con Intel Iris Xe) o con GPUs antiguas (p. ej. MX130 con compute capability 5.0, que solo
admite `float32`) es la opción más práctica. Si tienes una GPU NVIDIA compatible con CUDA:
`uv sync --extra cuda` (unos 1,5 GB de librerías) y `device = "cuda"`. Compara antes con
`memorylog audio benchmark`.

## Datos

En `%LOCALAPPDATA%\memorylog\` (se puede cambiar con `[storage] data_dir`):

| Ruta | Contenido |
|---|---|
| `memorylog.db` | SQLite (WAL, FTS5): sesiones, capturas, transcripciones, cursores, índice de búsqueda |
| `screenshots\AAAA-MM-DD\` | capturas JPEG |
| `audio_spool\` | trozos de audio pendientes de transcribir (temporal) |
| `audio\AAAA-MM-DD\` | audio archivado, solo con `keep_raw_audio = true` |
| `models\` | modelo de Whisper descargado |
| `daily\AAAA-MM-DD.md` | exportación diaria (carpeta configurable con `[export] dir`) |
| `ui.json` | puerto y token de la interfaz mientras está abierta |
| `ui_secret` | token de acceso a la interfaz (bórralo para revocar las cookies) |
| `logs\` | `daemon.log`, `mcp.log`, `audio-worker.log` y `ui.log`, rotados (5 × 1 MB) |

**Retención y borrado retroactivo**: una vez al día se borran las imágenes con más de
`screenshot_days` días (7 por defecto) y, si se conserva el audio, los WAV con más de
`raw_audio_days`. Opcionalmente `[retention] ocr_text_days` (0 = conservar siempre) purga
el texto OCR antiguo de la base de datos y de FTS5. Si olvidaste excluir una ventana o
tramo sensible, `memorylog purge --from ... --to ... --process ... --pattern ...` simula el
borrado y `--apply` (tras pedir confirmación; `--yes` la omite) lo ejecuta en todas las
tablas, FTS5 y ficheros en disco, y regenera los Markdown diarios afectados. Lo mismo se
puede hacer desde la página **Privacidad** de la interfaz web (simular, escribir BORRAR y
borrar). La página **Estado** muestra el latido del daemon (`status.json`). Para revisar
o compactar la BD: `memorylog db stats` y `memorylog db vacuum`.

## Conexión con Claude y otros clientes (MCP)

Regístralo una vez para todos tus proyectos:

```powershell
claude mcp add --scope user memorylog -- C:\Git\memorylog\.venv\Scripts\python.exe -m memorylog mcp
```

Si conectas varios clientes MCP (por ejemplo, Claude Code, Claude Desktop y Antigravity),
asigna a cada uno un cursor propio con `--cursor` (o la variable `MEMORYLOG_CURSOR`) para
que `get_pending` y `mark_processed` no se pisen entre sí. Ejecuta `uv run memorylog mcp-config`
para imprimir los fragmentos listos para copiar y pegar:

```powershell
C:\Git\memorylog\.venv\Scripts\python.exe -m memorylog mcp --cursor antigravity
```

Se registra con `python.exe -m memorylog` y no con `memorylog.exe`. Cada sesión abierta
mantiene en marcha su servidor MCP, y si este bloquea `memorylog.exe`, `uv sync` no puede
actualizar el proyecto.

El servidor solo lee la base de datos (salvo avanzar cursores). Funciona aunque el
colector no esté en marcha, pero entonces no hay datos nuevos.

| Herramienta | Qué hace |
|---|---|
| `get_timeline(start, end?, after?)` | Actividad del rango, fusionada en bloques por aplicación, con reuniones `📞`, líneas `♪` de audio intercaladas y totales. `start`/`end` en ISO 8601 o `AAAA-MM-DD` (día completo), en hora local. |
| `get_meetings(start, end?, after?)` | Lista las reuniones detectadas en el rango con su `#id`, duración, aplicación, número de segmentos y extracto del audio. |
| `get_meeting_transcript(meeting_id, after?, include_ids?)` | Transcripción completa de una reunión concreta (`#id` devuelto por `get_meetings`), paginada si es larga. |
| `update_meeting(meeting_id, title?, notes?)` | Actualiza el título y/o resumen/notas de una reunión (visible en la web y en el Markdown). |
| `get_audio_transcript(start, end?, after?, speaker?, include_ids?)` | Texto completo del audio del rango, en párrafos por persona/fuente y aplicación (filtrable por `speaker`). Avisa si quedan trozos pendientes de transcribir en cola. |
| `get_speakers()` | Lista los perfiles de voz registrados con su número de muestras y segmentos atribuidos. |
| `get_unidentified_voices(start?, end?, limit?)` | Lista segmentos recientes con vector de voz sin identificar (`#id`, hora, app y texto) de cualquier aplicación. |
| `label_speaker(name, segment_ids? \| meeting_id+voice_label, ...)` | Asigna un nombre a segmentos o a `Voz N` en una reunión, guarda su vector y re-identifica voces coincidentes. |
| `rename_speaker(old_name, new_name)` | Renombra un perfil de voz existente conservando sus muestras y segmentos. |
| `get_screen_text(start, end?, after?)` | Texto OCR de las capturas del rango: una línea por captura con hora, `#id`, monitor y aplicación. Omite las repetidas y trunca cada texto a 600 caracteres. |
| `get_screenshot_ocr(shot_id)` | Texto OCR completo (sin truncar) y metadatos de una captura concreta (`#id`). |
| `get_context(ts, minutes=5)` | Contexto alrededor de un instante (`ts ± minutes`, 1–60): reuniones, bloques de ventana, audio completo y OCR más cercano en una sola llamada (ideal tras `search`). |
| `get_stats(start, end?, group_by="app")` | Totales agregados de actividad, reuniones y audio agrupados por aplicación (`app`, con porcentajes), por día (`day`) o por hora local (`hour`). |
| `get_status()` | Estado del colector (en marcha/en pausa/detenido y último latido), reunión activa, cola de audio pendiente y contadores de OCR. |
| `get_pending(limit=200, after?, cursor?)` | Lo registrado después del cursor indicado (por defecto el del servidor), con extractos del audio nuevo. **No avanza el cursor.** Termina con `up_to:` y, si hay más, indica el `after` para la página siguiente. |
| `search(query, start?, end?, kind?, app?, sort?, after?)` | Búsqueda de texto completo en títulos (🪟), transcripciones (♪) y texto de pantalla (🖼), sin distinguir tildes. Admite `"frases exactas"` y prefijos `term*`, filtro `kind=title\|audio\|screen`, filtro `app`, orden `sort=recent\|relevance` (BM25), agrupación `×N` y paginación con `after`. |
| `mark_processed(up_to, cursor?)` | Avanza el cursor. Es idempotente, nunca retrocede y nunca supera la hora actual ni el inicio de la sesión en curso. El audio se marca por id, así que lo que se transcribe con retraso sigue apareciendo como pendiente. |

**Paginación**: si un rango largo (por ejemplo, una semana) no cabe en una respuesta,
`get_timeline`, `get_meetings`, `get_meeting_transcript`, `get_audio_transcript` y
`get_screen_text` terminan con «Hay más…» y la llamada exacta con `after` que devuelve
la página siguiente, sin cortar nada.

Flujo típico: *"¿Qué he hecho desde la última vez?"* → Claude llama a `get_pending`,
resume y después llama a `mark_processed(up_to)`.

Ejemplo de salida:

```
2026-09-30 09:00–12:00 · activo 2h41m · inactivo 19m
09:02–09:47 45m Code.exe — store.py - memorylog | test_cursor.py
09:47–09:49 2m [actividad excluida]
09:49–10:10 21m [inactivo]
10:02–10:40 38m ♪ ms-teams.exe (es): «Buenos días, repasamos el estado del proyecto…»
10:10–10:11 40s cambios breves: explorer.exe, chrome.exe
Totales: Code.exe 1h30m · chrome.exe 50m · OUTLOOK.EXE 21m
Audio: 35m de voz transcrita
```

Los bloques de menos de 15 s se agrupan como "cambios breves" (los vistazos breves
`A → B (<15 s) → A` se absorben en `A` con `[timeline] fold_micro_switches = true`), el
audio dentro de una reunión `📞` se resume bajo su propia línea con enlace a
`get_meeting_transcript`, y los huecos de más de un minuto sin datos (colector parado)
aparecen como `[sin datos]`. Cada respuesta tiene como máximo 8000 caracteres
(`[timeline] max_output_chars`); si hay más, se pagina.

## Exportación a Markdown

Cada 10 minutos (`[export] interval_min`) se regenera por completo `AAAA-MM-DD.md` del
día actual. La escritura es atómica: se escribe en un temporal y se renombra. Después de
medianoche también se cierra el fichero del día anterior. Cada fichero contiene una tabla de tiempo por aplicación, una sección `## Reuniones` (si
hubo llamadas detectadas), la línea de tiempo por bloques (con reuniones `📞` intercaladas)
y una sección `## Audio` con las transcripciones completas.

## Abrirlo como una app

```powershell
uv run memorylog shortcut on      # acceso directo «memorylog» en el menú Inicio, con icono
uv run memorylog shortcut off
```

Búscalo como «memorylog» en Inicio y, si quieres, ánclalo a la barra de tareas (clic
derecho → Anclar a la barra de tareas). Si memorylog no está en marcha, lo arranca. Si ya
lo está, abre la interfaz web.

## Arranque automático al iniciar sesión

```powershell
uv run memorylog autostart on      # crea un acceso directo en la carpeta Inicio
uv run memorylog autostart off
uv run memorylog autostart status
```

El acceso directo lanza `C:\Git\memorylog\.venv\Scripts\pythonw.exe -m memorylog daemon`,
sin ventana de consola. También puedes crearlo a mano: pulsa `Win+R`, escribe
`shell:startup` y crea ahí un acceso directo con ese comando.

## Consumo

Medido con `scripts/measure_idle.py` sobre el proceso del intérprete, con la
configuración por defecto (muestreo cada 2 s y capturas cada 30 s del monitor activo):

| Fecha | Duración | CPU media (1 núcleo) | CPU p95 | CPU máx. | CPU media (equipo, 8 CPU lógicas) | RSS medio | USS medio |
|---|---|---|---|---|---|---|---|
| 2026-09-30 | 5 min, uso normal, 2 monitores | 0,14 % | 0,0 % | 9,4 % | 0,017 % | 77 MB | 48 MB |

Los picos corresponden a las capturas (redimensionado, hash y JPEG), cada 30 s.

Con el audio activado (i7-8565U, modelo `small`, CPU int8, 4 hilos):

| Proceso | Medida | Resultado |
|---|---|---|
| Daemon con captura de audio, en silencio | 2 min | 0,95 % de un núcleo de media (máx. 4,7 %), 90 MB RSS |
| Transcriptor (proceso aparte, prioridad baja) | 32 s de voz en español | 11–15 s (factor de tiempo real 0,35–0,47), pico de 570 MB; se libera al terminar |
| Transcriptor | 12 s de voz en inglés | 8 s (factor 0,65) |
| Transcriptor con `beam_size = 1` | 32 s de voz en español | 12 s (factor 0,39) |

Es decir, una hora de voz cuesta unos 20–30 minutos de CPU en segundo plano. El audio
pendiente ocupa unos 1,9 MB por minuto con sonido y se borra al transcribirlo.

**Hilos del transcriptor** (`cpu_threads`; 22 s de voz, mismo texto en los tres casos):

| `cpu_threads` | CPU del equipo mientras transcribe | Tiempo | Factor de tiempo real |
|---|---|---|---|
| 4 | 50 % | 8,6 s | 0,39 |
| **2 (por defecto)** | **25 %** | **10,8 s** | **0,48** |
| 1 | 13 % | 14,4 s | 0,64 |

El valor por defecto es 2: el pico baja a la mitad y solo tarda un 25 % más, y sigue siendo
el doble de rápido que el tiempo real. El número de hilos no cambia la calidad.

En un portátil más moderno (**Intel Core i7-1355U**, 10 núcleos / 12 hilos, 32 GB RAM,
CPU `int8`, `beam_size = 5`, audio real de reunión de 172 s en español):

| Modelo | Hilos | Carga | Factor de tiempo real (RTF) | RAM worker |
|---|---|---|---|---|
| `small` | 4 / 8 | 1–2 s | 0,49 / 0,31–0,35 | ~570 MB |
| `large-v3-turbo` | 6 (prioridad baja) | ~3,6 s | ~0,89 | ~1,1 GB |
| `large-v3-turbo` | 8 | 3,6–6,6 s | 0,54–0,95 | ~1,1 GB |

En equipos con ≥16 GB de RAM, `large-v3-turbo` con `cpu_threads = 6` y
`worker_idle_exit_s = 1800` mejora notablemente la precisión en jerga técnica y términos
de negocio manteniéndose por debajo del tiempo real.

OCR e interfaz:

| Proceso | Medida | Resultado |
|---|---|---|
| OCR de Windows (hilo del daemon, prioridad baja) | 10 capturas reales de 1280 px | 190 ms por captura de media (máx. 230 ms), unos 1.300 caracteres, +16 MB de RAM |
| Interfaz web (proceso aparte, siempre activa por defecto) | en uso | 64 MB RSS, ~0 % CPU en reposo |

Con capturas cada 10 s, el OCR supone como mucho un 2 % de un núcleo, y menos con la
deduplicación. El texto ocupa unos 0,5 MB por hora activa entre texto e índice.

Cada captura ocupa unos 90–150 KB (1280×720, JPEG 70). Con la deduplicación, una
pantalla estática no genera ficheros nuevos.

> En Windows, `.venv\Scripts\pythonw.exe` es un lanzador que arranca el intérprete real
> como proceso hijo. Mide el hijo (`--pid`).

## Desarrollo

```powershell
uv run pytest
uv run ruff check
```

Las pruebas usan dobles de Win32 y no necesitan pantalla. Cubren: sesiones, fusión del
timeline, cursor y paginación, exclusiones (incluida una prueba de principio a fin que
comprueba que de una ventana excluida no queda nada en la base de datos, en disco ni en
los logs), deduplicación por hash, retención, Markdown y herramientas MCP. En audio
cubren: resampleo, troceo, atribución y descarte de aplicaciones excluidas, spool,
worker con un transcriptor falso, ingesta idempotente, migración de la base de datos,
cursor con transcripción tardía, filtro de alucinaciones y que ningún texto transcrito
llegue a los logs. En la fase 3 cubren: estados y deduplicación del OCR con un motor
falso, OCR real de Windows (marca `ocr`), recarga de configuración (válida, inválida o con
`data_dir` distinto) y la interfaz: token, `Host`, CSRF, API, imágenes, búsqueda, ajustes
que conservan comentarios y escucha solo en `127.0.0.1`.

### Decisiones de diseño

- **Dos procesos**: el cliente de Claude arranca y cierra el servidor MCP cuando quiere,
  así que la captura vive en un daemon aparte, que es el único que escribe.
- **Estados de sesión** (`active`, `idle`, `locked`, `paused`, `excluded`) en lugar de
  `is_idle`, para que los huecos excluidos y las pausas sean filas propias sin datos.
- **Marcas de tiempo en milisegundos enteros** (UTC), para que `up_to` sea exacto al ir y
  volver entre texto ISO y la base de datos.
- **pHash propio** (`collector/phash.py`, numpy) en lugar de `imagehash`, que arrastra
  scipy y PyWavelets (unos 40 MB) solo para esto.
- **Atajo con `RegisterHotKey`** en lugar de `pynput`/`keyboard`: estos instalan un hook
  de teclado global que ve todas las pulsaciones, mientras que `RegisterHotKey` solo
  recibe la combinación registrada.
- **Silero VAD en ONNX, el que trae faster-whisper**, en lugar del paquete `silero-vad`,
  que depende de PyTorch (más de 200 MB).
- **Transcripción en un proceso aparte**: el modelo (unos 570 MB) no infla el daemon, un
  fallo nativo no lo tumba, y el proceso se cierra al quedarse sin trabajo.
- **El spool en disco** hace de cola entre captura y transcripción, y sobrevive a
  reinicios. La ingesta es idempotente (`chunk_key`).
- **Descarga del modelo solo explícita**: el daemon y el transcriptor cargan el modelo
  por ruta, con `HF_HUB_OFFLINE=1`.
- **OCR de Windows en lugar de RapidOCR**: viene con el sistema y con el idioma ya
  instalado. RapidOCR añadiría unos 15 MB de modelos sin mejorar el resultado aquí.
- **Interfaz en un proceso aparte**: el daemon no carga FastAPI; solo la supervisa
  (comprueba cada 30 s que siga viva). Con `always_on = false` solo existe mientras la usas.
- **tomlkit** para escribir `config.toml` sin perder los comentarios.

### Limitaciones conocidas

- Ver un vídeo sin tocar teclado ni ratón cuenta como inactividad para las ventanas, pero
  su audio sí se transcribe.
- Solo se captura el dispositivo de salida por defecto. Las aplicaciones que usan audio
  en modo exclusivo no se oyen en el loopback.
- Las apps UWP se atribuyen a su proceso real cuando es posible, no a
  `ApplicationFrameHost.exe`.
- Si el equipo se apaga de golpe, la sesión abierta se cierra en su último latido, que se
  guarda cada 10 s.
