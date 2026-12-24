#!/usr/bin/env bash
# Run from the Mac. Send the working source, including uncommitted edits, without
# uploading a local Manifest, preferences, or the repository's Git history.
set -euo pipefail
cd "$(dirname "$0")/../.."
preset=${1:-smoke}
case "$preset" in
    smoke|full|compare) ;;
    *) echo "Usage: bash benchmarks/gpu/popeye.sh [smoke|full|compare]" >&2; exit 2 ;;
esac
if [[ ! -f ../FastSimpleTensors.jl/src/FastSimpleTensors.jl ]]; then
    echo "Place the FastSimpleTensors.jl checkout next to TNQS before submitting." >&2
    exit 1
fi

pack_sources() {
    local -a files tensors
    files=(Project.toml src ext examples/*.jl benchmarks/*.jl benchmarks/gpu/{Project.toml,*.jl,run.sbatch})
    tensors=(-C .. FastSimpleTensors.jl/{Project.toml,src,ext})
    if [[ "$preset" == compare ]]; then
        # macOS bsdtar reads the tagged archive from stdin via @-.
        git archive --prefix=old/ v0.6.2 Project.toml src ext |
            COPYFILE_DISABLE=1 tar --no-xattrs -czf - "${files[@]}" benchmarks/gpu/compare.{sh,sbatch} @- "${tensors[@]}"
    else
        COPYFILE_DISABLE=1 tar --no-xattrs -czf - "${files[@]}" "${tensors[@]}"
    fi
}

log=$(mktemp /tmp/tnqs-popeye.XXXXXXXX)
echo "Local log: $log"
{
    echo "TNQS $(git rev-parse --short HEAD) + working edits, $preset"
    pack_sources | ssh popeye "
        set -eu
        umask 077
        dir=\$(mktemp -d \"\$HOME/tnqs-gpu.XXXXXXXX\")
        mkdir \"\$dir/tnqs\"
        cd \"\$dir/tnqs\"
        echo \"Popeye directory: \$dir/tnqs\"
        tar -xzf -
        mv FastSimpleTensors.jl ..
        trap 'for log in *.log; do if test -f \"\$log\"; then echo \"=== \$log ===\"; cat \"\$log\"; fi; done' EXIT
        if test '$preset' = compare; then
            sbatch --wait --output=compare.log benchmarks/gpu/compare.sbatch
        else
            sbatch --wait --output=gpu.log benchmarks/gpu/run.sbatch $preset
        fi
    "
} 2>&1 | tee "$log"
