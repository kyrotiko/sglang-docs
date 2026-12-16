#!/usr/bin/env bash
# 在 Ascend 宿主机执行：bash scripts/create_container.sh
# 可选 CONTAINER 和 CONTAINER_HOME 只改变默认值。回车默认确认创建或重建。
set -euo pipefail

die() { printf '错误：%s\n' "$*" >&2; exit 1; }

choose_image() {
    local rows id ref size choice
    local -a ids=() refs=()
    rows=$(docker image ls --no-trunc --format '{{.ID}}\t{{.Repository}}:{{.Tag}}\t{{.Size}}')
    printf '\n本地镜像（%s）\n' "$(hostname)"
    while IFS=$'\t' read -r id ref size; do
        [[ -n $id ]] || continue
        ids+=("$id")
        refs+=("$ref")
        printf '  %3d  %-12s  %-10s  %s\n' "${#ids[@]}" "${id:7:12}" "$size" "$ref"
    done <<< "$rows"
    ((${#ids[@]})) || die '本机没有可用的 Docker 镜像。'

    while :; do
        read -rp '请选择镜像序号 [1]（q 退出）: ' choice || exit 1
        case $choice in q|Q) exit 0 ;; esac
        choice=${choice:-1}
        if [[ $choice =~ ^[1-9][0-9]{0,5}$ ]] && ((choice <= ${#ids[@]})); then
            image_id=${ids[choice-1]}
            image_ref=${refs[choice-1]}
            # Docker 对缺少仓库名或标签的镜像显示 <none>，此时只能用 ID。
            if [[ $image_ref == *'<none>'* ]]; then image_ref=$image_id; fi
            return
        fi
        printf '请输入 1 到 %d 之间的序号。\n' "${#ids[@]}" >&2
    done
}

prepare_host() {
    local path
    local -a cards=()
    for path in /dev/davinci[0-9]*; do
        [[ $path =~ ^/dev/davinci[0-9]+$ && -c $path ]] && cards+=("$path")
    done
    ((${#cards[@]})) || die '没有检测到 /dev/davinciN 字符设备，请在 NPU 宿主机执行。'
    for path in "${cards[@]}" /dev/davinci_manager /dev/hisi_hdc; do
        [[ -c $path ]] || die "缺少设备：$path"
        devices+=(--device "$path")
    done
    printf '检测到 %d 个 NPU 设备节点。\n' "${#cards[@]}"

    for path in /usr/local/sbin /usr/local/Ascend/driver /etc/ascend_install.info; do
        [[ -e $path ]] || die "缺少 Ascend 挂载源：$path"
        mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
    done
    for path in /usr/local/Ascend/firmware /var/queue_schedule /home/weights; do
        if [[ -e $path ]]; then
            mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
        fi
    done
    [[ -d /mnt ]] || die '缺少 /mnt，请检查数据盘。'
    mounts+=(--mount type=bind,src=/mnt,dst=/mnt)
    if [[ -z $container_home ]]; then
        container_home=/home/y00627667
        if [[ -d /mnt/share/y00627667 && ! -d $container_home ]]; then
            container_home=/mnt/share/y00627667
        fi
    fi
    container_home=$(realpath -m -- "$container_home")
    case $container_home in
        /home/weights|/home/weights/*) die '不能把权重目录当作 HOME。' ;;
        /home/*) mounts+=(--mount "type=bind,src=$container_home,dst=$container_home") ;;
        /mnt/*) [[ -d $container_home ]] || die "请先检查数据盘挂载：$container_home" ;;
        *) die 'CONTAINER_HOME 必须是 /home 或 /mnt 下的目录。' ;;
    esac
    if [[ -d $container_home/experiment ]]; then
        mounts+=(--mount "type=bind,src=$container_home/experiment,dst=/experiment")
    fi
}

# 只在切换完成前回滚。不要按名字删除容器，名字可能已被其他进程占用。
rollback() {
    if [[ -n $new_id ]]; then
        docker rm -f "$new_id" >/dev/null || printf '请手动检查临时容器 %s\n' "$new_id" >&2
    fi
    if [[ -n $backup ]]; then
        docker rename "$old_id" "$name" || printf '原容器仍为 %s，请手动恢复名称。\n' "$backup" >&2
    fi
}

main() {
    local name default_name=${CONTAINER:-yy_test} container_home=${CONTAINER_HOME:-}
    local image_id image_ref rows existing id action=创建 answer old_id='' old_auto_remove=''
    local -a devices=() mounts=()
    [[ $# == 0 ]] || die '本脚本不需要参数。'
    command -v docker >/dev/null || die '找不到 docker 命令。'
    prepare_host
    choose_image
    read -rp "容器名 [$default_name]: " name || exit 1
    name=${name:-$default_name}
    [[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]] || die "无效的容器名：$name"
    rows=$(docker container ls -a --no-trunc --format '{{.Names}}\t{{.ID}}')
    while IFS=$'\t' read -r existing id; do
        if [[ $existing == "$name" ]]; then old_id=$id; break; fi
    done <<< "$rows"

    printf '\n目标容器：%s\n新镜像：%s (%s)\nHOME：%s\n' "$name" "$image_ref" "${image_id:7:12}" "$container_home"
    printf '使用 privileged、host 网络和 host IPC，挂载 /mnt 和 HOME。请只选可信镜像。\n'
    if [[ -n $old_id ]]; then
        docker inspect --format '已有容器：{{.Name}}  {{.State.Status}}  {{.Config.Image}}{{range .Mounts}}{{println}}{{.Source}} -> {{.Destination}}{{end}}' "$old_id"
        old_auto_remove=$(docker inspect -f '{{.HostConfig.AutoRemove}}' "$old_id")
        action=重建
        printf '重建将停止并删除原容器。未挂载的文件（例如 /workspace 下的改动）会丢失！\n'
    fi
    read -rp "确认${action}容器 $name？[Y/n] " answer || exit 1
    case $answer in
        ''|[yY]|[yY][eE][sS]) ;;
        *) printf '已取消。\n'; return 0 ;;
    esac

    local -a create_args=(--privileged --network host --ipc host --shm-size 16g --restart always)
    # Docker 18.09 没有 --pull。新旧版本都在创建前后核对镜像 ID，避免启动错误镜像。
    if [[ $(docker create --help) == *--pull* ]]; then create_args+=(--pull=never); fi
    [[ $(docker image inspect -f '{{.Id}}' "$image_ref") == "$image_id" ]] ||
        die "本地镜像 $image_ref 已变更或不存在，请重新选择。"
    mkdir -p -m 700 -- "$container_home"
    local new_id='' backup=''
    trap rollback EXIT
    new_id=$(docker create "${create_args[@]}" \
        --env "HOME=$container_home" --workdir "$container_home" \
        "${devices[@]}" "${mounts[@]}" --entrypoint sleep "$image_ref" infinity)
    [[ $(docker inspect -f '{{.Image}}' "$new_id") == "$image_id" ]] ||
        die "无法确认新容器使用的是所选镜像 $image_ref，已取消启动。"
    docker start "$new_id" >/dev/null
    docker exec "$new_id" bash -ec '
        npu-smi info -l
        test -w "$HOME"
        for f in .bashrc .profile .config .cache; do
            if [[ -e /root/$f && ! -e $HOME/$f && ! -L $HOME/$f ]]; then
                cp -a -- "/root/$f" "$HOME/"
            fi
        done
    '
    if [[ -n $old_id ]]; then
        [[ $(docker inspect -f '{{.Name}}' "$old_id") == "/$name" ]] || die '原容器已变更，取消切换。'
        docker rename "$old_id" "$name-old-${old_id:0:12}"
        backup="$name-old-${old_id:0:12}"
    fi
    docker rename "$new_id" "$name"
    trap - EXIT
    if [[ -n $old_id ]]; then
        printf '新容器已就绪，正在清理原容器 %s。\n' "$backup"
        docker stop -t 30 "$old_id" >/dev/null
        if [[ $old_auto_remove != true ]]; then docker rm "$old_id" >/dev/null; fi
    fi
    printf '创建成功：%s\n进入容器：docker exec -it %s bash\n' "$name" "$name"
}

main "$@"
