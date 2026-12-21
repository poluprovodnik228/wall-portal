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
  ];
in
pkgs.mkShell {
  packages = with pkgs; [
    cargo
    rustc
    gcc
    pkg-config
    cmake
    nodejs
    python3
  ] ++ runtimeLibs;

  # wgpu/winit dlopen the graphics stack at runtime; expose it to cargo run.
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;

  shellHook = ''
    echo "wall-portal dev shell: cargo $(cargo --version | cut -d' ' -f2)"
  '';
}
