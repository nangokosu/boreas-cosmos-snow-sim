. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
export UV_PROJECT_ENVIRONMENT=$ROOT/venv_alpasim RUSTUP_HOME=$ROOT/rustup CARGO_HOME=$ROOT/cargo CARGO_BUILD_JOBS=8
export PATH=$ROOT/cargo/bin:$PATH
