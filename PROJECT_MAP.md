# Карта проекта Wall Portal (Rust / wgpu: macOS Metal & Linux Vulkan/GL)

Кроссплатформенное нативное приложение (macOS и Linux X11/Wayland) для проекционного маппинга «портала в стене» (off-axis перспектива + MadMapper-подобный вывод на второй HDMI-экран + встроенный HTTPS/WSS-трекер для телефона).

---

## 1. Структура файлов

```text
wall-portal-rs/
├── Cargo.toml                  # Зависимости, thin LTO в release, macOS AppKit FFI (objc2 + raw-window-handle)
├── Cargo.lock
├── README.md                   # Быстрый старт, зависимости Linux, горячие клавиши
├── PROJECT_MAP.md              # Архитектурная карта проекта (этот файл)
├── AGENT.md                    # Инструкции и инварианты для AI-агентов
├── tools/
│   ├── fetch_bluemap.py        # Скачивание тайлов/текстур с BlueMap-сервера в кэш (+manifest)
│   ├── parse_diag.py          # Разбор логов [diag] в сводную таблицу FPS
│   └── snap_web.swift         # Скриншот веб-страницы (WKWebView) для мобильного UI
├── android/                    # Нативное Android-приложение трекинга лица (Kotlin, Camera2 + MediaPipe)
│   ├── app/src/main/java/com/wallportal/facetracker/
│   │   ├── MainActivity.kt          # UI, калибровка, диагностика, сборка PosePacket
│   │   ├── CameraController.kt      # Camera2/ImageReader YUV→Bitmap, выбор 60 FPS, выдержка/ISO
│   │   ├── FaceTracker.kt           # MediaPipe Face Landmarker LIVE_STREAM, один кадр в работе
│   │   ├── CoordinateCalibration.kt # 3D-центр глаз → координаты портала, метры
│   │   ├── PosePacket.kt            # Бинарный протокол WPF1 (совпадает с android_face_server.rs)
│   │   ├── PoseTcpClient.kt         # latest-only TCP 127.0.0.1:3445, ping/pong, reconnect
│   │   └── LatestValue.kt           # Слот «только последнее значение»
│   └── tools/download_face_landmarker.sh  # Закреплённая модель + SHA-256
├── docs/
│   ├── marker-detection.md    # Отчёт по надёжности детекции меток (из marker-lab)
│   └── android-face-tracking-plan.md  # План и критерии проверки Android-трекинга лица
├── src/
│   ├── main.rs                 # winit ApplicationHandler, 2 окна (macOS/Linux X11/Wayland), 3-колоночный UI (egui), рендер-цикл не зависит от окна настроек
│   ├── renderer.rs             # wgpu-рендерер (Metal / Vulkan / GL), frustum culling + detail radius, окно-в-стене (стена/откосы/рама/стекло), RT до 1920×1080, dual-window present
│   ├── shaders.wgsl            # Все WGSL-шейдеры (блоки BlueMap, LOD1, руины/тоннель, GLB-модель, небо, погода, маппер и метки)
│   ├── bluemap.rs              # Парсер бинарных .prbm тайлов BlueMap, Texture2DArray атлас, запечка LOD1 мешей
│   ├── model.rs                # Лёгкий GLB-парсер (без новых зависимостей): вершины 24 Б, чанки 16×8×16 (u16 + base_vertex), raycast, мип-цепочка
│   ├── mapper.rs               # Модель поверхностей (Quad / Polygon / Mask), триангуляция earcutr, inputRect
│   ├── math.rs                 # Off-axis проекция, 2D проективная гомография (8x8), расчёт атмосферы день/ночь
│   ├── scenes.rs              # Процедурная геометрия: Руины, Неоновый тоннель, небесная сфера, окно в стене (стена+откосы+рама+подоконник+стекло)
│   ├── tracker_server.rs       # Встроенный TLS (rustls+rcgen) + axum сервер (/tracker, /markers, /ws) + QR
│   └── android_face_server.rs  # Локальный TCP 127.0.0.1:3445: WPF1-кадры, latest-only поза, ping/pong, тесты
└── assets/
    ├── layout.json             # Сохранённая раскладка поверхностей, размеры портала, чувствительность и точки
    ├── web/
    │   ├── tracker.html        # Мобильный клиент: камера по 4 меткам (PnP), WebXR (AR), тачпад, пульт
    │   └── shared.css          # Graphite-тема для мобильной страницы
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
 [Телефон: HTTPS + WSS :3443] ──▶ tracker_rx ──┐
 [OnePlus: ADB reverse TCP :3445] ─▶ latest slot ─┴─▶ WallPortalApp (источник: метки | лицо; target_eye -> smoothed_eye)
                                                        │
 [Клавиатура/Мышь + egui UI] ───────────────────────────▼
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

* **[src/main.rs](file:///Users/pidop/wall-portal-rs/src/main.rs)**
  * `WallPortalApp` — состояние приложения, два окна (`control_win`, `projector_win`), таймер поиска внешнего монитора (`find_external_monitor`), закладки перелётов (`Flight`), адаптивное масштабирование offscreen-текстуры (`QualityMode::Auto` / `Sharp` / `Fast`). Кадр рисуется из `RedrawRequested` любого из окон (`render_frame`), поэтому проектор продолжает работать при свёрнутом окне настроек. `TrackerEvent::Mapping` применяет 4 точки с телефона к выбранной поверхности (`points` у квада/маски или `warp_corners` у полигона); каждый кадр `tick_simulation` сравнивает выбранную поверхность с кэшем и при изменениях шлёт точки обратно на телефоны. Команды `prev-surface`/`next-surface` переключают выбранную поверхность.
  * `apply_render_scale` — размер offscreen RT берётся по разрешению проектора (если открыт) или по пиксельному размеру превью-сцены ноутбука и умножается на `render_scale`.
  * Авто-качество (`Авто 60`) — приоритет чёткости: старт с 1.0, таймеры FPS сбрасываются после загрузки BlueMap, шаги 1.0 → 0.85 → 0.8 (минимум 0.8), понижение при устойчивом avg < 46 с кулдауном 6 с, повышение не раньше 45 с стабильных ≥59 FPS; падение вскоре после повышения блокирует повышение до конца сессии (`auto_raise_locked`).
  * `elevate_projector_above_menubar` — через `raw-window-handle` + `objc2` поднимает уровень `NSWindow` проектора до `26` (выше `NSMainMenuWindowLevel = 24`) и включает `NSWindowCollectionBehavior` (`273`), убирая верхнюю полосу macOS на HDMI.
  * `compute_stage_rects` — раскладка центрального холста в режиме `Output` или `Input + Output`.
  * `pick_village_at` / `reset_village_camera` — выбор локации кликом по модели «Деревня» в режиме обзора (NDC → `PortalRenderer::pick_village`, камера центрируется на точку попадания) и сброс камеры деревни; после вызова `egui_ctx.run` сбрасывается фокус egui (`stop_text_input`), чтобы `Tab` не перехватывался навигацией фокуса и не «съедал» следующие горячие клавиши.
  * `build_egui_ui` — 3-колоночный интерфейс в стиле MadMapper: верхняя панель инструментов, левая панель слоёв/маппинга, правая панель 3D-мира и QR-трекинга.
  * Обработка паник (`std::panic::set_hook` -> `crash.log`) и событий окон/мониторов (`runtime.log`).

* **[src/renderer.rs](file:///Users/pidop/wall-portal-rs/src/renderer.rs)**
  * `PortalRenderer` — инициализация `wgpu` (Metal backend), загрузка WGSL-пайплайнов (`block_pipeline`, `lowres_pipeline`, `simple_pipeline`, `lines_pipeline`, `model_pipeline`, `sky_pipeline`, `weather_pipeline`, `mapper_pipeline`).
  * `ensure_village_loaded` / `pick_village` / `village_focus_pos` / `village_model_matrix` / `village_light_uniforms` — ленивая загрузка GLB-модели «Деревня» (`assets/models/`, `~/Downloads`, `WP_VILLAGE_MODEL`) в кэш `GpuVillage` (один VB/IB, чанки, атлас с мипами, bind group с `scene_uniform_buf`), CPU-raycast по чанкам/треугольникам для выбора локации, точное центрирование выбранной точки на центральном луче окна с учётом смещения глаз от трекинга (`village_focus_pos`) и матрица камеры `T(0,-0.05,-0.25) · S(scale) · Rx(-pitch) · Ry(-yaw) · T(-pos)`; при отсутствии файла поиск повторяется не чаще раза в 2 с, ошибка парсинга кэшируется и показывается в UI.
  * `sync_surfaces` — пересобирает вершинные буферы только при изменении `points` (`cached_points`), считает матрицу гомографии через `compute_homography_to_unit_square` и обновляет `MapperUniforms` (`homography`, `input_rect`, `params`, `flags`, `extra`, `markers`).
  * `render_scene` — для BlueMap рисует hires-тайл, только если его XZ-прямоугольник ближе `state.bm_hires_radius` блоков к камере `bm_origin.xz`; LOD1-шейдер отбрасывает те же тайлы по `SceneUniforms::lod` и показывает дальний рельеф.
  * `render_to_window` — использует фактический размер `frame.texture` (`tex_w × tex_h`) для `set_viewport` / `set_scissor_rect` и `egui_wgpu::ScreenDescriptor`, поддерживает одновременную отрисовку Input-превью и Output-поверхностей в заданные viewport-прямоугольники.

* **[src/shaders.wgsl](file:///Users/pidop/wall-portal-rs/src/shaders.wgsl)**
  * `vs_block` / `fs_block` — рендер чанков BlueMap с `Texture2DArray`, AO, sunlight/blocklight, туманом (smoothstep-фактор и цвет тумана `fog_col` считаются в вершинном шейдере) и освещением на предвычисленных на CPU константах кадра `scene.bm_sun_col`/`bm_sky_col`/`bm_night`. `BlockVertex` упакован в 32 байта (snorm8 нормали, unorm8 цвет/AO, свет в полубайтах), тайлы сварены и рисуются индексными буферами.
  * `fs_wall` / `fs_trim` / `vs_glass` / `fs_glass` — стена с проёмом и контактной тенью, откосы по нормалям; рама в стиле Minecraft (`fs_trim`: процедурные пиксельные текстуры дубовых досок, брёвен и плиты-подоконника, метка материала в цвете вершины); стекло с бликами от положения глаз, грязью, каплями и потёками (усиление в дождь по `weather.velocity`).
  * `vs_lowres` / `fs_lowres` — дальний LOD1-ландшафт (цвет тумана также из вершинного `fog_col`, тинт дня `scene.bm_sun_tint`): `hires_mask` и расстояние до тайла определяют, где показывать LOD1 вместо hires (за пределами радиуса детализации). Цвет и blocklight сэмплятся из нативной текстуры карты LOD1 (1 пиксель/блок; top-half RGB + blocklight в альфе), а не из интерполированных вершинных цветов.
  * `vs_model` / `fs_model` — статическая GLB-модель «Деревня»: готовая `scene.village_mvp` (одно умножение mat4 вместо двух, без лишнего varying `world_pos`), освещение в вершинном шейдере в модельном пространстве (`scene.village_light`/`village_up` — солнце и up, повёрнутые в модель на CPU) с передачей одного `shade: f32` вместо нормали, атлас из `group(0) binding(1/2)` (общий `SceneUniforms` в binding 0), отсечение `tex.a < 0.5` без сортировки.
  * `vs_sky` / `fs_sky` — процедурный купол неба с солнцем, облаками fbm и ночными звёздами.
  * `vs_mapper` / `fs_mapper` — проективная коррекция, сглаживание краёв (`feather`), виньетка, теплота стены, чёрные маски (`SurfaceType::Mask`), флип/поворот UV, калибровочная сетка с диагоналями и отрисовка 4 угловых fiducial-меток (`eval_fiducial_4x4`).

* **[src/bluemap.rs](file:///Users/pidop/wall-portal-rs/src/bluemap.rs)**
  * `load_bluemap_assets` — читает `manifest.json`, `settings.json`, декодирует PNG из `textures.json` в `32×32` `Texture2DArray`, парсит 88 `.prbm` файлов (`parse_prbm_vertices`, по 1 вершинному буферу на тайл с готовым AABB) и запекает 4 `LOD1` PNG в `128×128` террейн-меши.

* **[src/model.rs](file:///Users/pidop/wall-portal-rs/src/model.rs)**
  * `find_village_model` — поиск GLB: `WP_VILLAGE_MODEL`, `assets/models/{village,minecraft_village,minecraft_village__aldea_de_minecraft}.glb` и любой `*.glb` в `assets/models/`, затем `~/Downloads/minecraft_village__aldea_de_minecraft.glb` и `~/Downloads/*village*.glb`.
  * `load_glb_model` — разбор GLB (JSON + BIN чанки через `serde_json`), обход узлов с матрицами/TRS, извлечение треугольных примитивов (POSITION/NORMAL/TEXCOORD_0, индексы u8/u16/u32), декодирование base-color PNG через `image`, упаковка `ModelVertex { position: [f32;3], normal: [i8;4], uv: [f32;2] }` (24 Б).
  * `build_chunks` / `raycast_model` — группировка треугольников по сетке 16×8×16, компактизация вершин чанка в порядке первого использования (24 Б: f32-позиция, snorm8-нормаль, f32-UV; snorm16/unorm16 форматы вершин на Intel Metal не рендерятся), локальные `u16`-индексы с `vertex_start` (чанки >65535 вершин дробятся), AABB чанков; Möller–Trumbore raycast с отсечением по AABB; `build_mip_chain` — 2×2 box-filter мип-цепочка для `create_texture_with_data`.
  * Атрибуция модели: «Minecraft Village / Aldea De Minecraft» — JoepHc, CC-BY 4.0, Sketchfab (`minecraft-village-aldea-de-minecraft-56dbc334264944b780ded06f2b782917`).

* **[src/mapper.rs](file:///Users/pidop/wall-portal-rs/src/mapper.rs)**
  * `Surface` (`SurfaceType::Quad`, `Polygon`, `Mask`), поля `points`, `warp_corners`, `input_rect`, `feather`, `brightness`, `vignette`, `warmth`, `opacity`, `flip_x`, `flip_y`, `uv_rot`.
  * `triangulate_clip_space` (через `earcutr`), `point_in_polygon`, обратная совместимость со старым `layout.json`.

* **[src/math.rs](file:///Users/pidop/wall-portal-rs/src/math.rs)**
  * `off_axis_view_proj` — асимметричная right-handed матрица усечённой пирамиды под `[0, 1]` глубину `wgpu`.
  * `compute_homography_to_unit_square` — решение `8×8` системы Гауссом с выбором главного элемента.
  * `compute_atmosphere` — расчёт направления солнца и цветов зенита/горизонта по `sun_strength`.

* **[src/tracker_server.rs](file:///Users/pidop/wall-portal-rs/src/tracker_server.rs) & [assets/web/tracker.html](file:///Users/pidop/wall-portal-rs/assets/web/tracker.html)**
  * Встроенный HTTPS+WSS сервер на порту `3443` (резервный `3444`) с самоподписанным сертификатом `rcgen`; сертификат и ключ кэшируются в `~/.wall-portal` и переиспользуются, пока LAN IP не изменился.
  * `TrackerServerInfo::set_portal_dims` / `set_surface` — broadcast-сообщение `{type:"config", portalW, portalH, surfaceIndex, surfaceCount, surfacePoints}` всем подключённым трекерам; последнее значение хранится в `ConfigState` и отправляется новому клиенту сразу при подключении.
  * Входящее `{type:"mapping", points:[[x,y]×4]}` → `TrackerEvent::Mapping` (точки клампятся в 0..1 на сервере).
  * Маршруты: `/tracker`, `/markers` (страница печати 4 SVG-меток `0x103f, 0x11c7, 0x11f8, 0x164b`), `/shared.css`, `/ws`.
  * Раскладка меток: 4 квадратные метки ~21 см в углах рамки, центры ±67 см (X) и ±32 см (Y) от центра портала (`marker_layout_uv` в `renderer.rs`, `fs_mapper` в `shaders.wgsl`, `getMarkerWallCorners` в `tracker.html`, инструкция на `/markers`).
  * **Android face tracker (`android/`, `src/android_face_server.rs`)**: `MainActivity` запускает `CameraController` (Camera2: high-speed `640×480` `[60,120]` через `GlPreviewReader`/`SurfaceTexture`+OpenGL ES с fallback на YUV `ImageReader` 640×480 `[30,30]`) и `FaceTracker` (MediaPipe Face Landmarker LIVE_STREAM, одно лицо, facial transformation matrix, GPU с fallback CPU, один кадр в полёте + latest pending, поворот кадра через `ImageProcessingOptions`: 90° основная / 270° фронтальная). `CoordinateCalibration` переводит 3D-центр глаз из канонической модели (середина углов глаз, см) в метры портала: камера `C + scale · signs · p_cam`, по умолчанию `signs=(-,+,−)`, `scale=0.01`; поддерживаются смещения и инверсия осей. `PoseTcpClient` шлёт только последний `WPF1`-пакет по `127.0.0.1:3445` (`adb reverse`), раз в 2 с ping/pong для RTT. Rust-модуль слушает только loopback, валидирует заголовок/длину/границы, отбрасывает дубли sequence, хранит один latest-слот и при разрыве очищает его; UI Wall Portal показывает статус/диагностику и выбирает источник `Метки (браузер)` / `Лицо (USB)` (поле `tracking_source` в layout, по умолчанию `markers`).
  * **Монитор камеры и отладочная схема трекинга на ПК**: `src/android_face_server.rs` принимает `WPF1` пакет типа 5 `Preview` (JPEG до 320 px, ~10 Гц, latest-only) и типа 4 `Debug` (sequence, capture timestamp, flags, count, 2D-точки лица 8-битной сеткой); Android-приложение шлёт последние 478 landmarks ~12 Гц и preview-кадр через `PoseTcpClient`. `src/main.rs` декодирует JPEG (`image` feature `jpeg`) и обновляет egui-текстуру, рисует камеру телефона со скелетом лица (`FACE_CONNECTIONS`, точка между глаз). Браузер `tracker.html` шлёт по WebSocket `{type:"debug",markers:[{id,corners}]}`; `tracker_server.rs` валидирует и передаёт `TrackerEvent::DebugMarkers` (≤4 квада) для квадратов меток. Устаревшие данные (>800 мс) сменяются надписью «нет данных». Видео не участвует в расчёте позы и не идёт на проектор.
  * В `tracker.html`: три режима ввода позы — **Камера по меткам** (детектор 640 px: адаптивный порог + поиск 4 углов с субпиксельным уточнением + планарный PnP `solvePoseFromMarkers` с отсечкой по ошибке репроекции; дедупликация по id, нужно ≥3 меток, One Euro-фильтр с усиленным сглаживанием Z и гейтингом скачков; размеры портала приходят по WebSocket), **AR без меток (WebXR)** с компенсацией рычага кисти, и **Тачпад**.

---

## 3. Известные слабые места и что стоит доработать

1. **Детектор меток камеры (`detectMarkers` в `tracker.html`)**:
   * Детектор работает на 640 px и терпит лёгкое размытие до ~3.5–4 м, но на яркой проекции, сильном смазывании или в темноте углы самодельных 4×4 меток всё ещё могут плавать. Практичнее распечатать `/markers` на матовой бумаге и подсветить, либо заменить самодельный детектор на полноценный WebAssembly OpenCV ArUco/AprilTag + субпиксельное уточнение углов (`cornerSubPix`) и фильтр Калмана.
2. **Офсет/центр WebXR при повороте телефона**:
   * Мобильный WebXR `local` reference space привязан к точке старта сессии, а на ровных стенах VIO ARCore дрейфует от движения самой проекции.
3. **Задержка и нагрузка двух `CAMetalLayer` на Intel UHD 620**:
   * На ноутбуке с двумя дисплеями разной частоты (60 Гц + 50 Гц HDMI) рекомендуется отключать превью на ноутбуке (`Превью: ВЫКЛ`) во время живого показа для максимальной плавности на проекторе.
   * На 1080p проекторе включайте `Авто 60` или `Быстро`: `Четко` (1920×1080) на встроенной графике может не держать 60 FPS.
