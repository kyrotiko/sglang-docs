#!/usr/bin/env bash
set -euo pipefail

container=${CONTAINER:-yy_pd_release_20261215}
image=${IMAGE:-swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B061}
container_home=/mnt/share/y00627667
if [[ $(findmnt -n -o FSTYPE -T "$container_home") != ext4 ]]; then
    printf 'Expected local ext4 storage at %s.\n' "$container_home" >&2
    exit 1
fi

devices=()
for device in /dev/davinci{0..7} /dev/davinci_manager /dev/hisi_hdc; do
    devices+=(--device "$device")
done
mounts=(--mount type=bind,src=/mnt,dst=/mnt
    --mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly
    --mount type=bind,src=/usr/local/sbin,dst=/usr/local/sbin,readonly)
for mount in /usr/local/Ascend/firmware /var/queue_schedule; do
    if [[ -d $mount ]]; then
        mounts+=(--mount "type=bind,src=$mount,dst=$mount")
    fi
done

docker run --pull never -dit --name "$container" --network host --ipc host --privileged \
    --env "HOME=$container_home" --workdir "$container_home" \
    "${devices[@]}" "${mounts[@]}" "$image" bash
