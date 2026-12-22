# AGENT.md — Инструкции для AI-агентов в репозитории Wall Portal

## 1. Контекст проекта

**Wall Portal** — нативное приложение для проекционного маппинга «окна в стене» с off-axis перспективой на Rust (`wgpu` + `winit` + `egui`), поддержкой двух экранов (настройки на ноутбуке + вывод на HDMI-проектор), загрузкой мира Minecraft (`.prbm` + `LOD1` из BlueMap) и встроенным HTTPS/WSS-сервером трекинга для смартфона.

Архитектурная схема всех модулей: [PROJECT_MAP.md](PROJECT_MAP.md).

## 2. Стек и целевые платформы

* **Язык:** Rust (`edition = "2021"`).
* **Графика:** `wgpu 23` (`Metal` на macOS, `Vulkan` с fallback на `GL` на Linux).
* **Окна и ввод:** `winit 0.30` (`x11` + `wayland-dlopen` на Linux, `AppKit` на macOS) + `egui 0.30` / `egui-wgpu 0.30`.
* **Сеть/TLS:** `axum 0.7`, `axum-server 0.7` (`tls-rustls`), `rustls 0.23` (`ring`), `rcgen 0.13`, `qrcode 0.14`.
* **Целевое железо:** встроенная графика уровня `Intel UHD Graphics 620` (macOS 12+ и Linux X11/Wayland).

## 3. Команды проверки и сборки

Всегда запускать после любых правок в `src/` или `assets/web/`:

```zsh
cargo test
cargo build --release
```

Для нативного Android-трекера (`android/`) дополнительно:

```bash
cd android
./tools/download_face_landmarker.sh
./gradlew testDebugUnitTest assembleDebug
```

Модель `face_landmarker.task`, APK и каталоги сборки не коммитить. На NixOS
динамически слинкованный `aapt2` из AGP требует патченного бинарника с именем
`aapt2` через `-Pandroid.aapt2FromMavenOverride=...` или `nix-ld`.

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
   * В `PortalRenderer::render_to_window` `set_viewport`, `set_scissor_rect` и `egui_wgpu::ScreenDescriptor` обязаны опираться на фактические `frame.texture.width()` и `frame.texture.height()`, а не только на `win_surf.config` (иначе `wgpu` паникует при рассинхроне с композитором Wayland/macOS).
4. **Кроссплатформенный вывод на второй HDMI-монитор:**
   * **macOS (`#[cfg(target_os = "macos")]`):** избегать `Fullscreen::Borderless(Some(mon))` при старте (ломает macOS Spaces); использовать безрамочное окно `WindowLevel::AlwaysOnTop` + `elevate_projector_above_menubar` (`NSWindow setLevel: 26`).
   * **Linux (`#[cfg(not(target_os = "macos"))]`):** использовать `Fullscreen::Borderless(Some(mon))` (`xdg_toplevel::set_fullscreen` на Wayland и `_NET_WM_STATE_FULLSCREEN` на X11), плюс fallback поиска второго монитора, когда `primary_monitor()` равен `None` на Wayland, и выбор `alpha_mode` из `caps.alpha_modes`.
5. **Синхронизация 4x4 fiducial-меток:**
   * Коды `0x103f`, `0x11c7`, `0x11f8`, `0x164b` и геометрия меток в [src/shaders.wgsl](src/shaders.wgsl), [src/renderer.rs](src/renderer.rs), [src/tracker_server.rs](src/tracker_server.rs) (`/markers`) и [assets/web/tracker.html](assets/web/tracker.html) должны меняться синхронно.
   * Раскладка: 4 квадратные метки по ~21 см в углах рамки, центры на ±67 см по X и ±32 см по Y относительно центра портала (UV-полуразмеры/смещения считает `marker_layout_uv` в `src/renderer.rs`; телефон повторяет их в `getMarkerWallCorners`; шейдер читает `mp.markers`/`mp.markers2`). ID: 0 — верх-лево, 1 — верх-право, 2 — низ-право, 3 — низ-лево.
6. **Синхронизация протокола Android-трекинга лица:**
   * Формат бинарных кадров `WPF1` в [src/android_face_server.rs](src/android_face_server.rs) и
     [android/app/src/main/java/com/wallportal/facetracker/PosePacket.kt](android/app/src/main/java/com/wallportal/facetracker/PosePacket.kt)
     должен совпадать побайтно: magic `WPF1`, version `1`, little-endian, pose payload 56 байт
     (sequence, capture/send timestamp µs, flags, x/y/z, yaw/pitch/roll, inference µs, FPS×10).
   * Поток поз — строго latest-only: без очереди и повтора старых пакетов. Rust проверяет
     конечность и границы X/Y ±5 м, Z 0.35–10 м; флаги `FLAG_FACE_VALID` и `FLAG_CALIBRATED`
     обязательны для применения позы. Порт слушается только на `127.0.0.1:3445` (ADB reverse).
   * Отладочный пакет `Debug` (тип 4, payload ≥20 байт: sequence u32, capture_ts u64, flags u32,
     count u16, reserved u16, затем count пар u8 x/y) содержит только 2D-точки лица для схемы
     на ПК; count ≤ 478. Браузерный `{type:"debug",markers:[{id,corners}]}` даёт квадраты
     меток. Схема в UI — только просмотр, без влияния на позу/управление.
   * Пакет `Preview` (тип 5, payload = sequence u32, capture_ts u64, width u16, height u16, JPEG)
     — низкочастотный монитор камеры для ноутбука (~10 Гц), не для расчёта позы и не для
     проектора; max payload 60000 байт, last-value слот, сбрасывается при разрыве.
   * Браузерный маркерный трекер остаётся запасным источником (`tracking_source = markers` по
     умолчанию для старых `layout.json`). Не смешивать источники в одном кадре.
7. **Никаких зашитых абсолютных путей пользователя:**
   * Для ассетов и логов использовать `resolve_assets_dir` / `resolve_log_path` (`CARGO_MANIFEST_DIR`, `current_exe()`, `./assets`, `/usr/share/wall-portal/assets`), чтобы бинарник работал и на macOS, и на любом Linux-дистрибутиве.
