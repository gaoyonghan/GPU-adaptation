#!/usr/bin/env bash
# Source this script with the profile in model_environment.csv.
activate_s5000_feature() {
    local directory runtime profile overlay python_env
    directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return
    runtime="${S5000_FEATURE_ENV_ROOT:-$directory}"
    if [[ -z ${S5000_FEATURE_ENV_ROOT:-} && -n ${S5000_ASSET_ROOT:-} ]]; then
        runtime="$S5000_ASSET_ROOT/image-feature-extraction/ludongxiao/environment"
    fi
    profile="${1:-base}"
    python_env="$runtime/.venv-musa52"
    overlay=""
    case "$profile" in
        base) ;;
        classic|modern) overlay="$runtime/wave2-$profile" ;;
        geo)
            if [[ -z ${S5000_GEO_ENV:-} ]]; then
                printf '请将 S5000_GEO_ENV 设为地理空间模型的 Python 3.12 MUSA 环境目录。\n' >&2
                return 1
            fi
            python_env="$S5000_GEO_ENV"
            overlay="$runtime/wave2-geo"
            ;;
        *)
            printf '未知的特征提取环境配置 %s。\n' "$profile" >&2
            return 2
            ;;
    esac
    if [[ ! -x "$python_env/bin/python" || ( -n "$overlay" && ! -d "$overlay" ) ]]; then
        printf '缺少 MUSA Python 或模型依赖。检查 %s 和 %s。\n' "$python_env" "${overlay:-基础环境}" >&2
        return 1
    fi
    export PATH="$python_env/bin:$PATH"
    export LD_LIBRARY_PATH="$python_env/lib:/usr/local/musa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ -n "$overlay" ]]; then
        export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
activate_s5000_feature "$@"
