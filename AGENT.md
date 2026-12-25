# AGENT.md — Инструкции для AI-агентов в репозитории Wall Portal

## 1. Контекст проекта

**Wall Portal** — нативное приложение для проекционного маппинга «окна в стене» с off-axis перспективой на Rust (`wgpu` + `winit` + `egui`), поддержкой двух экранов (настройки на ноутбуке + вывод на HDMI-проектор), загрузкой мира Minecraft (`.prbm` + `LOD1` из BlueMap), 3D-деревней Minecraft (GLB) и трекингом положения глаз через Kinect v1.

Архитектурная схема всех модулей: [PROJECT_MAP.md](PROJECT_MAP.md).

## 2. Стек и целевые платформы

* **Язык:** Rust (`edition = "2021"`).
* **Графика:** `wgpu 23` (`Metal` на macOS, `Vulkan` с fallback на `GL` на Linux).
* **Окна и ввод:** `winit 0.30` (`x11` + `wayland-dlopen` на Linux, `AppKit` на macOS) + `egui 0.30` / `egui-wgpu 0.30`.
* **Трекинг:** Kinect v1 (Xbox 360) через `libfreenect`, загружаемую динамически (`dlopen`, libfreenect main API, только суб-устройство камеры). Без сетевых/TLS зависимостей.
* **Сеть не используется:** встроенных серверов и внешних трекеров нет; поза берётся только с локального Kinect.
* **Целевое железо:** встроенная графика уровня `Intel UHD Graphics 620` (macOS 12+ и Linux X11/Wayland).

## 3. Команды проверки и сборки

Всегда запускать после любых правок в `src/`:

```zsh
cargo test
cargo build --release
```

На NixOS: `nix-shell --run 'cargo test'` (в `shell.nix` уже есть `cargo`, `gcc` и `freenect`).

При работе с git:
* Никогда не коммитить `/target/`, `crash.log`, `runtime.log`, `*.log`, `.DS_Store`.
* Если `git push` по HTTPS падает с `HTTP 400` на большом пакете ассетов `assets/bluemap/`, использовать:
  ```zsh
  git -c http.postBuffer=524288000 -c http.version=HTTP/1.1 push origin main
  ```

## 4. Критические инварианты кодовой базы

1. **Выравнивание Uniform-структур WGSL (`16` байт):**
   * Любое изменение полей `SceneUniforms`, `WeatherUniforms`, `MapperUniforms` в [src/renderer.rs](src/renderer.rs) обязано зеркально совпадать с [src/shaders.wgsl](src/shaders.wgsl) (иначе Metal/Vulkan/GL валидация упадёт).
2. **Нулевые аллокации GPU-буферов маппера на горячем пути:**
   * В `PortalRenderer::sync_surfaces` вершинный буфер поверхности пересоздаётся только при изменении `s.points` (`cached_points != s.points`). Не возвращай пересоздание `vertex_buf` на каждом кадре.
3. **Размеры текстуры swapchain при ресайзе/фулскрине:**
   * В `PortalRenderer::render_to_window` `set_viewport`, `set_scissor_rect` и `egui_wgpu::ScreenDescriptor` обязаны опираться на фактические `frame.texture.width()` и `frame.texture.height()`, а не только на `win_surf.config`.
4. **Кроссплатформенный вывод на второй HDMI-монитор:**
   * **macOS (`#[cfg(target_os = "macos")]`):** избегать `Fullscreen::Borderless(Some(mon))` при старте; использовать безрамочное окно `WindowLevel::AlwaysOnTop` + `elevate_projector_above_menubar`.
   * **Linux (`#[cfg(not(target_os = "macos"))]`):** использовать `Fullscreen::Borderless(Some(mon))`, плюс fallback поиска второго монитора, когда `primary_monitor()` равен `None` на Wayland, и выбор `alpha_mode` из `caps.alpha_modes`.
5. **Kinect v1 (`src/kinect.rs`):**
   * `libfreenect` загружается через `dlopen` (сборка не должна требовать `-lfreenect`). Для 1473 мотор/LED идут через аудио-USB: сначала пробуется `FREENECT_DEVICE_MOTOR | FREENECT_DEVICE_CAMERA`, при ошибке — авто-загрузка `audios.bin` через аудио-контекст, затем откат на `FREENECT_DEVICE_CAMERA`. Не убирать фолбэк: без прошивки/udev-правил камера должна продолжать работать.
   * `detect_head` выбирает верхнюю связную компоненту ближайшего крупного объекта (не только самую большую: тёмный воротник может отделить голову от туловища) и проверяет depth-skeleton: ширина головы в метрах, наличие плеч/туловища ниже и центрирование; не ослаблять проверки без тестов на узкие/висящие предметы. Координаты переводятся в систему портала: X вправо, Y вверх, Z от стены к зрителю; поддерживаются инверсии, поворот камеры (крен/наклон/рыскание) и смещения.
   * Потоки depth и RGB запускаются вместе на суб-устройстве камеры; превью в UI переключается между глубиной и RGB. LED и наклон мотора применяются в фоновом потоке; команды `set_tilt_degs` throttled до ~2 с, иначе аудио-USB-обмен вызывает ресинк потока камеры. При `auto_tilt = true` мотор доворачивается по вертикальному отклонению головы от центра кадра (см. `auto_tilt_delta`, мёртвая зона, ограничение шага). Калибровка `KinectConfig` (включая параметры захвата, `preview_rgb`, `led_mode`, `tilt_deg`, `auto_tilt`) сохраняется в `assets/layout.json` в поле `kinect`; `smoothing` — общий ползунок плавности в UI. Старые/неизвестные поля layout игнорируются. Udev-правило для всех трёх USB-устройств Kinect — `tools/99-kinect.rules`; прошивку `audios.bin` в репозиторий не коммитить.
   * Правая панель содержит вкладки «Сцена» и «Кинект»; параметры и превью Kinect не должны ломать остальные секции сцены.
6. **Веб-пульт (`src/web_remote.rs`, `assets/web/remote.html`):**
   * HTTP-сервер использует только `std::net` и общее состояние `Arc<Mutex<WebShared>>`; команды идут в главный поток через `mpsc` (`drain_web_commands`), без блокировки рендера.
   * Страница встроена (`include_str!`), не зависит от внешних CDN; не ломать мобильную вёрстку и не хранить секреты в API. Сервер слушает LAN без авторизации — предупреждение есть в README.
   * URL веб-пульта и QR-код должны вычисляться динамически из текущего LAN IP (мониторинг раз в секунду), а не хардкодиться под конкретную сеть; при смене Wi‑Fi QR перегенерируется через `refresh_web_qr`.
   * Положение Kinect относительно проекции задаётся перетаскиванием маркера по 2D-полю в ПК (`kinect_position_pad`) и на телефоне (`#kinectPad`); оба меняют одни и те же `KinectConfig.offset_x/offset_y` и синхронизируются через `/api/state` / `/api/kinect`.
   * Сырые координаты глаз стабилизируются в `kinect.rs` (`EyeStabilizer`: медиана 3 кадров + One Euro по осям, Z сильнее) до попадания в `KinectSnapshot`. Углы слоёв из веб-пульта интерполируются в `apply_web_surface_targets`, а не применяются скачком; при локальном перетаскивании на ПК цель очищается.
   * Для доступа с телефона порт должен быть разрешён файрволом (`allowedTCPPortRanges` 8080–8090 или `WP_WEB_PORT`).
   * Обновления углов слоя из веб-пульта должны сохраняться в `layout.json` и сразу отражаться в ПК-интерфейсе.
7. **Никаких зашитых абсолютных путей пользователя:**
   * Для ассетов и логов использовать `resolve_assets_dir` / `resolve_log_path` (`CARGO_MANIFEST_DIR`, `current_exe()`, `./assets`, `/usr/share/wall-portal/assets`), чтобы бинарник работал и на macOS, и на любом Linux-дистрибутиве.
