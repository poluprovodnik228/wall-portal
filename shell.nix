{ pkgs ? import <nixpkgs> {} }:

let
  runtimeLibs = with pkgs; [
    libxkbcommon
    wayland
    xorg.libX11
    xorg.libXcursor
    xorg.libXi
    xorg.libXrandr
    xorg.libxcb
    vulkan-loader
    fontconfig
    freetype
    libGL
    freenect
  ];
in
pkgs.mkShell {
  packages = with pkgs; [
    cargo
    rustc
    gcc
    pkg-config
    cmake
    python3
    xkeyboard-config
  ] ++ runtimeLibs;

  # wgpu/winit dlopen the graphics stack at runtime; expose it to cargo run.
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;

  # winit's Wayland backend creates an xkbcommon context on the first seat
  # keyboard event and unwraps `Context::new()`. Without the XKB data tree
  # (common on NixOS when xkeyboard-config is not in systemPackages) that
  # panics with `XKBNotFound` (see crash.log). Point libxkbcommon at the store
  # path from the dev shell so launching via `nix-shell --run` always finds it.
  XKB_CONFIG_ROOT = "${pkgs.xkeyboard-config}/share/X11/xkb";

  shellHook = ''
    export XKB_CONFIG_ROOT="${pkgs.xkeyboard-config}/share/X11/xkb"
    if [ ! -d "$XKB_CONFIG_ROOT" ]; then
      echo "warning: xkeyboard-config not found at $XKB_CONFIG_ROOT" >&2
    fi
    echo "wall-portal dev shell: cargo $(cargo --version | cut -d' ' -f2)"
  '';
}
