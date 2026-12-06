# The pinned LimiX constructor creates this publisher-local path even with its disk cache disabled.
decisionlift_host_model_env=()
if [[ "${DECISIONLIFT_CONTAINER_PROVIDER:-}" == limix_2 ]]; then
    decisionlift_limix_mount_root="${XDG_CACHE_HOME:?An allocation-owned runtime cache is required}/limix-mnt"
    # The sealed image contains /mnt. Its read-only root cannot create a nested bind destination.
    mkdir -p -- "$decisionlift_limix_mount_root/public/lijiansheng0830cache"
    decisionlift_limix_mount="$decisionlift_limix_mount_root:/mnt:ro"
    export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+$APPTAINER_BINDPATH,}$decisionlift_limix_mount"
    # The control image consumes Apptainer bind variables. Restore the explicit bind on the Slurm host.
    decisionlift_host_model_env=(/usr/bin/env "APPTAINER_BINDPATH=$APPTAINER_BINDPATH")
fi
