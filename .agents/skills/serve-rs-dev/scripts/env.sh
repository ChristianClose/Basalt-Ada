export NO_PROXY='*' no_proxy='*'
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PATH=$HOME/toolchain/bin:$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$HOME/basalt-target
export CC=$HOME/toolchain/bin/cc
export CXX=$HOME/toolchain/bin/c++
cd /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs
