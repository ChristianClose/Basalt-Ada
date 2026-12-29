# One-time toolchain setup inside the archlinux WSL distro (idempotent). Run with:
#   .agents\skills\serve-rs-dev\scripts\wslrun.cmd setup_toolchain.sh
# Needs Walmart VPN or Eagle WiFi (everything comes from Artifactory). Installs micromamba, a conda-forge
# gcc/g++/cmake/make/perl toolchain into ~/toolchain, rustup + stable Rust into ~/.cargo, and points cargo
# at the Artifactory crates mirror.
set -e
A=https://generic.ci.artifacts.walmart.com/artifactory
export NO_PROXY='*' no_proxy='*'
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
mkdir -p ~/.local/bin ~/tmp-dl
cd ~/tmp-dl

echo "== micromamba"
if [ ! -x ~/.local/bin/micromamba ]; then
  curl -fsSL -o mm.tar.bz2 "$A/conda-forge-releases-conda-release-remote/linux-64/micromamba-2.3.3-0.tar.bz2"
  tar -xjf mm.tar.bz2 bin/micromamba
  mv bin/micromamba ~/.local/bin/micromamba
fi
~/.local/bin/micromamba --version

echo "== C toolchain from conda-forge (via artifactory)"
export MAMBA_ROOT_PREFIX=~/mamba
if [ ! -d ~/toolchain ]; then
  ~/.local/bin/micromamba create -y -p ~/toolchain --override-channels \
    -c "$A/api/conda/conda-forge-releases-conda-release-remote" \
    gcc_linux-64 gxx_linux-64 cmake make binutils pkg-config perl
fi
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-gcc ~/toolchain/bin/cc
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-gcc ~/toolchain/bin/gcc
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-g++ ~/toolchain/bin/c++
ls ~/toolchain/bin | grep -E '^(cc|gcc|cmake|make|perl)$'

echo "== rustup from artifactory"
export RUSTUP_DIST_SERVER="$A/static-rust-lang-generic-release-remote"
export RUSTUP_UPDATE_ROOT="$A/static-rust-lang-generic-release-remote/rustup"
if [ ! -x ~/.cargo/bin/rustup ]; then
  curl -fsSL -o rustup-init "$A/static-rust-lang-generic-release-remote/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
  chmod +x rustup-init
  ./rustup-init -y --profile minimal --default-toolchain stable --no-modify-path
fi

mkdir -p ~/.cargo
cat > ~/.cargo/config.toml <<EOF
[source.crates-io]
replace-with = "walmart"

[source.walmart]
registry = "sparse+$A/api/cargo/rust-lang-cargo-release-remote/index/"

[net]
git-fetch-with-cli = false
EOF
export PATH=~/toolchain/bin:~/.cargo/bin:$PATH
rustc --version
cargo --version
echo DONE
