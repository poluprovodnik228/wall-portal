# Карта проекта Wall Portal (Rust / wgpu: macOS Metal & Linux Vulkan/GL)

Кроссплатформенное нативное приложение (macOS и Linux X11/Wayland) для проекционного маппинга «портала в стене» (off-axis перспектива + MadMapper-подобный вывод на второй HDMI-экран + трекинг положения глаз через Kinect v1).

---

## 1. Структура файлов

```text
wall-portal-rs/
├── Cargo.toml                  # Зависимости, thin LTO в release, macOS AppKit FFI (objc2 + raw-window-handle)
├── Cargo.lock
├── README.md                   # Быстрый старт, зависимости Linux, Kinect/udev, горячие клавиши
├── PROJECT_MAP.md              # Архитектурная карта проекта (этот файл)
├── AGENT.md                    # Инструкции и инварианты для AI-агентов
├── shell.nix                   # Dev-shell NixOS (cargo, gcc, freenect и графические runtime-библиотеки)
├── tools/
│   ├── fetch_bluemap.py        # Скачивание тайлов/текстур с BlueMap-сервера в кэш (+manifest)
│   └── parse_diag.py           # Разбор логов [diag] в сводную таблицу FPS
├── src/
│   ├── main.rs                 # winit ApplicationHandler, 2 окна (macOS/Linux X11/Wayland), 3-колоночный UI (egui), вкладка «Кинект»
│   ├── kinect.rs               # libfreenect через dlopen, поток глубины 640×480, детектор головы и калибровка
│   ├── renderer.rs             # wgpu-рендерер (Metal / Vulkan / GL), frustum culling + detail radius, окно-в-стене (стена/откосы/рама/стекло), RT до 1920×1080, dual-window present
│   ├── shaders.wgsl            # Все WGSL-шейдеры (блоки BlueMap, LOD1, руины/тоннель, GLB-модель, небо, погода, маппер)
│   ├── bluemap.rs              # Парсер бинарных .prbm тайлов BlueMap, Texture2DArray атлас, запечка LOD1 мешей
│   ├── model.rs                # Лёгкий GLB-парсер (без новых зависимостей): вершины 24 Б, чанки 16×8×16 (u16 + base_vertex), raycast, мип-цепочка
│   ├── mapper.rs               # Модель поверхностей (Quad / Polygon / Mask), триангуляция earcutr, inputRect
│   ├── math.rs                 # Off-axis проекция, 2D проективная гомография (8x8), расчёт атмосферы день/ночь
│   ├── scenes.rs               # Процедурная геометрия: Руины, Неоновый тоннель, небесная сфера, окно в стене (стена+откосы+рама+подоконник+стекло)
│   ├── flight.rs               # Полёт камеры WASD/Space/Shift и закладки
│   ├── web_remote.rs           # Локальный HTTP-сервер веб-пульта: /api/state, /api/kinect, /api/surface/*, /api/projection, /api/preview (JPEG)
│   └── ...
└── assets/
    ├── layout.json             # Сохранённая раскладка поверхностей, размеры портала, калибровка и точки
    ├── web/remote.html         # Мобильный веб-пульт (трапеция, Kinect, превью, мотор/LED)
    ├── models/                 # (опционально) village.glb — модель «Деревня» кладётся пользователем, в репозиторий не входит
    └── bluemap/
        ├── manifest.json       # Индекс 88 hires-тайлов и 4 LOD1-тайлов мира Minecraft
        ├── settings.json       # Размеры тайлов, смещения и ambientLight
        ├── textures.json       # Base64-текстуры блоков (упаковываются в 32x32 Texture2DArray)
        ├── tiles/              # 88 бинарных .prbm тайлов высокой детализации
        └── lowres/             # 4 PNG-тайла карты высот/цвета/света (LOD1)
```

---

## 2. Поток рендера и архитектура окон

```text
 [Kinect v1: USB depth 640×480 mm] ──▶ kinect.rs worker ──▶ детектор головы (X/Y/Z глаз в метрах портала)
                                                          │
 [Клавиатура/Мышь + egui UI] ─────────────────────────────┴▶ WallPortalApp (target_eye -> smoothed_eye)
                                                          │
                                           PortalRenderer::render_scene(&render_state)
                                             │  (1 проход в offscreen Rgba8Unorm + Depth32Float)
                                             ├─ 1. Hires .prbm тайлы (AABB frustum culling, 1 draw/тайл)
                                             ├─ 2. LOD1 террейн (4 индексных меша)
                                             ├─ 3. Процедурные миры (Руины / Тоннель) / GLB-модель «Деревня» (чанки с frustum culling)
                                             ├─ 4. Небо (Early-Z сфера z/w = 1.0, облака и звёзды)
                                             └─ 5. Частицы погоды (260 instanced billboard-квадов)
                                                        │
                          ┌─────────────────────────────┴─────────────────────────────┐
                          ▼                                                           ▼
      Окно 1: control_win (Ноутбук)                               Окно 2: projector_win (HDMI)
      • Панели MadMapper + Input/Output превью                    • Без рамки, ровно по ext_mon
      • PresentMode::AutoNoVsync (не тормозит HDMI)               • macOS NSWindow setLevel(26) > MenuBar (24)
      • Сетка/узлы редактирования в preview_rect                  • Чистый чёрный фон + вывод поверхностей
```

### Ключевые модули и символы

* **[src/main.rs](src/main.rs)**
  * `WallPortalApp` — состояние приложения, два окна (`control_win`, `projector_win`), таймер поиска внешнего монитора (`find_external_monitor`), закладки перелётов (`Flight`), адаптивное масштабирование offscreen-текстуры (`QualityMode::Auto` / `Sharp` / `Fast`). Кадр рисуется из `RedrawRequested` любого из окон (`render_frame`), поэтому проектор продолжает работать при свёрнутом окне настроек.
  * Правая панель разделена на вкладки `RightTab::Scene` («Сцена»: мир, окно в стене, взгляд/сглаживание) и `RightTab::Kinect` («Кинект»: статус, превью глубины/RGB, калибровка, draggable-поле положения Kinect относительно картинки `kinect_position_pad`, мотор/LED/акселерометр).
  * `sync_kinect` — забирает свежий снимок из `KinectDevice`, обновляет egui-текстуры превью глубины и RGB, применяет мёртвую зону `jitter_deadband_m` и переносит координаты глаз в `target_eye`; `tick_simulation` сглаживает цель критически демпфированной пружиной (`spring_step`) до 60 FPS (30 FPS детекции → плавное движение), удерживает последнюю позу при потере головы и включает «Дыхание в покое» только при отключённом сенсоре.
  * `build_egui_ui` — 3-колоночный интерфейс в стиле MadMapper: верхняя панель инструментов (статус Kinect + FPS), левая панель слоёв/маппинга, правая панель сцены и Kinect.
  * `elevate_projector_above_menubar` — через `raw-window-handle` + `objc2` поднимает уровень `NSWindow` проектора до `26` (выше `NSMainMenuWindowLevel = 24`) и включает `NSWindowCollectionBehavior` (`273`), убирая верхнюю полосу macOS на HDMI.
  * `compute_stage_rects` — раскладка центрального холста в режиме `Output` или `Input + Output`.
  * `pick_village_at` / `reset_village_camera` — выбор локации кликом по модели «Деревня» в режиме обзора и сброс камеры деревни.
  * Обработка паник (`std::panic::set_hook` -> `crash.log`) и событий окон/мониторов (`runtime.log`).

* **[src/kinect.rs](src/kinect.rs)**
  * `FreenectApi::load` — динамическая загрузка `libfreenect` (`libfreenect.so.0` / `.so` / `.dylib`, env `WALL_PORTAL_FREENECT_LIB`, поиск в `/nix/store`), без линковки на этапе сборки. Использует main API libfreenect (`freenect_init`, `freenect_open_device`, `freenect_find_depth_mode(MEDIUM, FREENECT_DEPTH_MM)`, `freenect_find_video_mode(MEDIUM, FREENECT_VIDEO_RGB)`, `freenect_start_depth/video`, `freenect_process_events`, а также `freenect_set_led`, `freenect_set_tilt_degs`, `freenect_update_tilt_state`, `freenect_get_tilt_state/degs`, `freenect_get_mks_accel`).
  * Сначала открывается `FREENECT_DEVICE_MOTOR | FREENECT_DEVICE_CAMERA`; для 1473 libfreenect сам подключает аудио-USB. Если мотор не открылся, выполняется автоматическая загрузка `audios.bin` (поиск по путям libfreenect, включая `~/.libfreenect/audios.bin`) через аудио-контекст, затем повторная попытка; при неудаче — откат на `FREENECT_DEVICE_CAMERA` без мотора/LED.
  * `KinectDevice::spawn` — фоновый поток `kinect-depth`: копирует кадры depth и RGB из callback, считает `detect_head`, строит превью глубины и RGB 160×120; перед MOTOR-открытием загружает `audios.bin` через аудио-контекст, использует `freenect_process_events_timeout` + watchdog 2 с для автопереподключения; раз в ~250 мс опрашивает акселерометр/LED, а команды наклона отправляет не чаще ~2 с (в экспериментальном режиме `auto_tilt` (по умолчанию off) — доворачивает по вертикальному положению головы с мёртвой зоной), публикует `KinectSnapshot` (`connected`, `error`, `fps`, `frames`, `preview`, `video_preview`, `video_fps`, `motor_available`, `tilt_deg`, `accel`, `head`). При ошибке/USB-разрыве переоткрывает поток с задержкой 0.5 с.
  * `detect_head` — гистограмма глубины находит ближайший крупный кластер; связная компонента с минимальной верхней границей (подходит и для отделённой от туловища головы) даёт верхнюю полосу, медиану глубины и центроид; depth-skeleton проверка требует человеческую ширину головы (0.09–0.36 м), плечи/туловище под ней (ширина плеч ≥1.35× головы, высота тела ≥0.18 м, центрирование); пиксели переводятся в метры через FOV X/Y, затем применяются инверсии, поворот камеры (крен/наклон/рыскание) и смещения `offset_x/y/z`. Высота полосы, запас ближнего плана и минимальный размер маски настраиваются в UI. Верхняя граница маски ограничена концом ближайшего кластера глубины, чтобы дальняя стена позади человека не сливалась с силуэтом на дистанции 2.5–3 м; связность силуэта не режется пошумленными перепадами глубины (ранняя версия с per-pixel continuity и заниженным порогом сильно фрагментировала голову и ухудшала трекинг). Результат — `KinectDetection { eye, head_box, depth_m, pixels }`.
  * `KinectConfig` — сериализуемая калибровка (`offset_x/y/z`, `fov_x_deg`, `fov_y_deg`, `min_depth_m`, `max_depth_m`, `invert_x/y`, `roll/pitch/yaw_deg`, `head_band_m`, `foreground_margin_m`, `min_head_px`, `preview_rgb`) с санитайзером; хранится в `layout.json` в поле `kinect`.

* **[src/renderer.rs](src/renderer.rs)**
  * `PortalRenderer` — инициализация `wgpu` (Metal / Vulkan / GL), загрузка WGSL-пайплайнов (`block_pipeline`, `lowres_pipeline`, `simple_pipeline`, `lines_pipeline`, `model_pipeline`, `sky_pipeline`, `weather_pipeline`, `mapper_pipeline`).
  * `ensure_village_loaded` / `pick_village` / `village_focus_pos` / `village_model_matrix` / `village_light_uniforms` — ленивая загрузка GLB-модели «Деревня» (`assets/models/`, `~/Downloads`, `WP_VILLAGE_MODEL`) в кэш `GpuVillage`, CPU-raycast по чанкам/треугольникам, центрирование выбранной точки с учётом положения глаз.
  * `sync_surfaces` — пересобирает вершинные буферы только при изменении `points` (`cached_points`), считает матрицу гомографии и обновляет `MapperUniforms` (`homography`, `input_rect`, `params`, `flags`, `extra`).
  * `render_scene` — для BlueMap рисует hires-тайл, только если его XZ-прямоугольник ближе `state.bm_hires_radius` блоков к камере; LOD1-шейдер отбрасывает те же тайлы и показывает дальний рельеф.
  * `render_to_window` — использует фактический размер `frame.texture` (`tex_w × tex_h`) для `set_viewport` / `set_scissor_rect` и `egui_wgpu::ScreenDescriptor`, поддерживает одновременную отрисовку Input-превью и Output-поверхностей.

* **[src/shaders.wgsl](src/shaders.wgsl)**
  * `vs_block` / `fs_block`, `vs_lowres` / `fs_lowres`, `vs_model` / `fs_model`, `vs_sky` / `fs_sky` — BlueMap, LOD1, GLB-деревня и небо.
  * `fs_wall` / `fs_trim` / `vs_glass` / `fs_glass` — стена с проёмом, откосы, Minecraft-рама и стекло с бликами/грязью/каплями, усиливающимися в дождь.
  * `vs_mapper` / `fs_mapper` — проективная коррекция, сглаживание краёв (`feather`), виньетка, теплота стены, чёрные маски (`SurfaceType::Mask`), флип/поворот UV и калибровочная сетка.

* **[src/bluemap.rs](src/bluemap.rs)**
  * `load_bluemap_assets` — читает `manifest.json`, `settings.json`, декодирует PNG из `textures.json` в `32×32` `Texture2DArray`, парсит `.prbm` тайлы и запекает LOD1 PNG в террейн-меши.

* **[src/model.rs](src/model.rs)**
  * `find_village_model` / `load_glb_model` / `build_chunks` / `raycast_model` / `build_mip_chain` — поиск, разбор и оптимизация GLB-модели деревни.
  * Атрибуция модели: «Minecraft Village / Aldea De Minecraft» — JoepHc, CC-BY 4.0, Sketchfab.

* **[src/mapper.rs](src/mapper.rs)**
  * `Surface` (`SurfaceType::Quad`, `Polygon`, `Mask`), поля `points`, `warp_corners`, `input_rect`, `feather`, `brightness`, `vignette`, `warmth`, `opacity`, `flip_x`, `flip_y`, `uv_rot`; `triangulate_clip_space` (earcutr), `point_in_polygon`.

* **[src/math.rs](src/math.rs)**
  * `off_axis_view_proj` — асимметричная right-handed матрица усечённой пирамиды под `[0, 1]` глубину `wgpu`.
  * `compute_homography_to_unit_square`, `compute_atmosphere`.

---

## 3. Известные слабые места и что стоит доработать

1. **Depth-трекинг Kinect v1**:
   * Детектор выбирает ближайший крупный объект и верхнюю связную компоненту; при наличии ближнего предмета (стул, стол) между Kinect и зрителем он может принять его за голову. Держите сенсор направленным на зрителя без препятствий; превью глубины показывает рамку захвата.
   * Оценка даёт центр головы, а не точное положение зрачков; смещение X/Y/Z во вкладке «Кинект» компенсирует монтаж и положение глаз.
   * При необходимости точного eye-tracking стоит добавить определение положения глаз по RGB/ИК или обученную модель поверх depth-карты.
2. **Задержка и нагрузка двух `CAMetalLayer` на Intel UHD 620**:
   * На ноутбуке с двумя дисплеями разной частоты (60 Гц + 50 Гц HDMI) рекомендуется отключать превью на ноутбуке (`Превью: ВЫКЛ`) во время живого показа.
   * На 1080p проекторе включайте `Авто 60` или `Быстро`: `Четко` (1920×1080) на встроенной графике может не держать 60 FPS.

---

## 4. Веб-пульт

`src/web_remote.rs` поднимает `TcpListener` на `0.0.0.0:8080..8090` (переопределяется `WP_WEB_PORT`, при занятости ищет следующий порт), раздаёт встроенную в бинарник `assets/web/remote.html` и раз в секунду пересчитывает LAN-адрес через default-route/`ip` в `WebShared::url`. `WallPortalApp::refresh_web_qr` по изменению URL перегенерирует QR-код (`qrcode`) и показывает его во вкладке «Кинект». Общее состояние (`WebShared`: `KinectSnapshot`, `KinectConfig`, `surfaces`, `selected_idx`, размеры портала, `smoothing`) обновляется в `WallPortalApp::publish_web` каждый кадр; команды с телефона приходят по `std::sync::mpsc::channel<WebCommand>` и применяются в `drain_web_commands` (настройки Kinect, углы трапеции Quad/warp-углы Polygon, выбор слоя, размеры портала, сброс взгляда). Превью глубины/RGB кодируется в JPEG по запросу `/api/preview?kind=depth|rgb`.
