# The pinned LimiX constructor creates this publisher-local path even with its disk cache disabled.
if [[ "${DECISIONLIFT_CONTAINER_PROVIDER:-}" == limix_2 ]]; then
    decisionlift_limix_cache="${XDG_CACHE_HOME:?An allocation-owned runtime cache is required}/limix"
    mkdir -p -- "$decisionlift_limix_cache"
    decisionlift_limix_mount="$decisionlift_limix_cache:/mnt/public/lijiansheng0830cache:rw"
    export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+$APPTAINER_BINDPATH,}$decisionlift_limix_mount"
fi
