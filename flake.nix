{
  description = "raiko - Qwen4-35B-A3B inference engine for one Tesla V100";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # nightly rust: the GPU kernels need the ptx-kernel ABI. flake.lock pins the exact day
    fenix.url = "github:nix-community/fenix";
    fenix.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = { self, nixpkgs, fenix }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      fx = fenix.packages.${system};
      rust = fx.combine [
        fx.latest.cargo
        fx.latest.rustc
        fx.latest.clippy
        fx.latest.rustfmt
        fx.targets.nvptx64-nvidia-cuda.latest.rust-std
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ rust ];
      };
    };
}
