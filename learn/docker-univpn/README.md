# Windows 一台电脑同时连多个 UniVPN，按机器选线路

在一个 Git Bash 窗口里运行 `ssh lab-a3`，走 A3 的 VPN；再开一个窗口运行 `ssh lab-a5`，走 A5 的 VPN。两个会话可以同时用，不必先断开另一个 VPN。浏览器、会议软件和其他没有指定代理的程序，继续使用 Windows 原来的网络。

做法是把 **UniVPN 装在各自的 Linux 容器里，只让需要访问内网的应用连接本机代理端口**。UniVPN 改的是所在容器的路由表，也就是这个容器用来决定“数据从哪张网卡出去”的规则。我们不在 Windows 上安装 UniVPN 网卡，不改系统代理、默认路由或 DNS。Docker Desktop 本身仍会使用自己的虚拟网络。

> **这台电脑已经搭好？** 不要再启动一套同端口的容器。按下表打开对应的 noVNC 页面登录，然后直接看 [第 3 步：SSH 按机器选线路](#ssh)。从零搭建则从第 1 步开始。

| 想去哪里 | 示例服务名 | 浏览器登录入口 | SSH 等工具用的 SOCKS5 | HTTP 代理 |
| --- | --- | --- | --- | --- |
| 线路 1：外网测试 | `vpn1` | [noVNC · 6901](http://127.0.0.1:6901/vnc.html) | `127.0.0.1:1080` | `127.0.0.1:8888` |
| 线路 2：A3 实验室 | `vpn2` | [noVNC · 6902](http://127.0.0.1:6902/vnc.html) | `127.0.0.1:1081` | `127.0.0.1:8889` |
| 线路 3：A5 实验室 | `vpn3` | [noVNC · 6903](http://127.0.0.1:6903/vnc.html) | `127.0.0.1:1082` | `127.0.0.1:8890` |

**三个端口各管一件事。** noVNC 是在浏览器里看容器桌面的工具，用来操作 UniVPN；SOCKS5 帮 SSH 这类程序建立 TCP 连接；HTTP 代理给支持它的应用使用。比如登录 A3 的页面用 `6902`，真正连 A3 机器用 `1081`，都不是目标机器自己的 SSH 端口 `22`。

已有部署的服务名和端口可能不同。先在原 Compose 文件所在目录运行 `docker compose ps`，根据 `SERVICE` 和 `PORTS` 两列找到对应线路，再替换下文的 `vpn2` 和示例端口。随附模板将端口绑定到 `127.0.0.1`，每条线路使用独立的桌面口令。

## 1. 用 Docker 启动三条独立线路

需要 Windows 上的 Docker Desktop（Linux 容器模式）和 [Git for Windows](https://gitforwindows.org/)。以下命令都在 **Git Bash** 运行。先确认单位允许使用容器版客户端及本机代理，并取得每条线路的 **VPN 网关地址、网关端口、认证方式**，以及一台允许访问的目标机器的 **地址、SSH 端口和账号**。

本例使用 [docker-univpn 的图形版镜像](https://github.com/zx900930/docker-univpn/blob/main/README_zh.md)，不是厂商官方镜像。它需要在容器内管理网络的权限 `NET_ADMIN` 和虚拟网卡设备 `/dev/net/tun`，不需要 `--privileged` 或 `--network=host`。使用前请确认镜像来源符合本单位要求。

### 准备文件

把本教程目录复制或解压到一个**新目录**，例如 `D:\tools\multi-univpn`。启动需要下面两个同级文件：

- [compose.yaml](compose.yaml)：每条线路一个容器、一个 Docker 网络、一份 `state/vpnN/` 登录配置。端口只绑定本机 `127.0.0.1`。
- [tinyproxy.conf](tinyproxy.conf)：让每个容器的 HTTP 代理转交给**同一个容器**里的 SOCKS5。示例统一设置这一项，不依赖上游版本的默认值。

```bash
cd /d/tools/multi-univpn
docker version
docker compose version
command -v ssh connect openssl
```

`connect` 是 Git Bash 附带的代理连接工具，后面的 SSH 命令会调用它。如果找不到，请先检查 Git for Windows 安装和当前终端。不要在 Windows 设置里打开全局代理。

### 生成本机桌面口令并启动

首次运行下面的命令，为三个 noVNC 桌面各生成一份独立的 8 字符口令。已有 `.env` 时不会覆盖。需要登录时在本地编辑器打开 `.env` 查看对应的 `VNC_PASSWORD_1`、`VNC_PASSWORD_2`、`VNC_PASSWORD_3`。

```bash
if [[ ! -e .env ]]; then
  (umask 077; for n in 1 2 3; do
    printf 'VNC_PASSWORD_%s=%s\n' "$n" "$(openssl rand -base64 6)"
  done > .env)
fi
mkdir -p state/vpn{1,2,3}
docker compose config --quiet && docker compose up -d
docker compose ps
```

只需要两条线可把 `up -d` 改成 `up -d vpn2 vpn3`。`running` 只代表容器启动了，**不代表已经登录 VPN**。这里使用手动登录，没有把 VPN 账号或密码写入 Compose。

`127.0.0.1:1081:1080` 的含义是：Windows 上访问 `127.0.0.1:1081`，Docker 把请求交给第二个容器里的 `1080`。三个容器内部都能用 `1080`，因为它们各有自己的网络；Windows 一侧必须使用不同的端口。

**怎么确认没有接管整台 Windows？** 在启动前、登录 VPN 后分别运行一次 `route.exe print -4`，对照 `0.0.0.0` 默认路由和目标内网路由。VPN 下发的路由应该出现在对应容器里（第 5 步），而不是作为新的 Windows 全局路由。VPN 允许到达哪些地址仍由网关决定，代理不能替代访问授权。

> **隐私和端口**：保留随附的 [.gitignore](.gitignore)，不要提交、转发 `.env`、`state/`、登录截图或含凭据的 `docker compose config` 输出。只想检查语法时使用 `config --quiet`。本机代理没有额外的用户认证，不要把端口改成 `0.0.0.0`；只绑定回环地址也意味着同机其他进程仍可能使用它。

## 2. 分别登录 UniVPN

以第二条线为例，打开 [http://127.0.0.1:6902/vnc.html](http://127.0.0.1:6902/vnc.html)。以下是用空白演示容器截取的实际界面，不含任何真实账号或网关。

| ① 点击「连接 / 連線 / Connect」 | ② 输入 `.env` 里的 `VNC_PASSWORD_2` |
| --- | --- |
| ![noVNC 首页的连接按钮](images/novnc-connect.png) | ![noVNC 的桌面密码输入框](images/novnc-password.png) |

进入桌面后，找到 **VPNConnect** 窗口，点击右上角的 **+ New Connection**。这里不用点旁边的 **Proxy Settings**，它不是给 Windows 上的 SSH 选线路用的。

![UniVPN 主界面，右上角是新建连接，左下角是连接按钮](images/univpn-home.png)

按管理员提供的资料选择 VPN 类型。以下是 **SSL VPN** 的新建连接页：

![SSL VPN 新建连接页面：名称、网关地址和端口分开填写](images/univpn-gateway.png)

- **Connection Name**：自己容易识别的名字，例如 `lab-a3`。
- **Gateway Address / Port**：填 VPN 登录网关和它的端口。**不是** A3 机器的 IP，也不是 `6902`、`1081` 或 `22`。截图中的 `443` 是界面默认值，不一定适用。
- 其他选项按单位要求配置。点 **OK**，回到主界面选中连接，点 **Connect**，这时才输入 **VPN 账号、密码或验证码**。遇到证书警告先向管理员核实，不跳过校验。

看到 `Status` 已连接、`Virtual IP Address` 有值后，再分别打开 `6901`、`6903`，登录另外两条线路。关掉浏览器标签页通常只是离开远程桌面；要断开 VPN，请在客户端点断开，或停止对应容器。

<a id="ssh"></a>

## 3. SSH 按机器选线路

### 先试一条命令

以下示例用文档保留地址 `192.0.2.10` 代替实际机器。把它、`your_user` 和 `22` 换成管理员给你的目标信息。**SSH 账号属于目标机器，不一定和 VPN 账号相同。**

```bash
ssh -p 22 -o 'ProxyCommand=connect -5 -S 127.0.0.1:1081 %h %p' your_user@192.0.2.10
```

`ProxyCommand` 让 SSH 先调用 `connect`。`-5 -S` 表示使用 SOCKS5；`%h` 和 `%p` 由 SSH 替换成目标地址和目标端口。首次连接时，用控制台或管理员提供的 SSH 主机密钥指纹核对目标身份，再继续登录。

### 以后只记机器名

在 Git Bash 运行 `mkdir -p ~/.ssh`，用编辑器打开 `~/.ssh/config`（默认是 Windows 用户目录下的 `.ssh\config`，没有 `.txt` 后缀）。**保留已有内容**，把下面两个专用条目放在宽泛的 `Host *` 规则前面。不要给 `Host *` 设置 VPN 代理。

```sshconfig
Host lab-a3
    HostName 192.0.2.10
    User your_user
    Port 22
    HostKeyAlias lab-a3
    ProxyCommand connect -5 -S 127.0.0.1:1081 %h %p

Host lab-a5
    HostName 192.0.2.10
    User your_user
    Port 22
    HostKeyAlias lab-a5
    ProxyCommand connect -5 -S 127.0.0.1:1082 %h %p
```

这里故意写了**相同的示例 IP**：即使两个实验室的私网地址撞号，`lab-a3` 也只找 `1081`、`lab-a5` 只找 `1082`。`HostKeyAlias` 让 SSH 分开保存两台机器的主机密钥，不会把同 IP 当成同一台主机。每个别名对应的指纹都要单独核对。

```bash
# 先看配置是否命中，不会连接远端
ssh -G lab-a3 | grep -E '^(hostname|port|hostkeyalias|proxycommand) '
ssh -G lab-a5 | grep -E '^(hostname|port|hostkeyalias|proxycommand) '

# 分别在两个终端执行；scp、sftp 也能复用同一别名
ssh lab-a3
ssh lab-a5
```

如果 Git Bash 能连、IDE 不能，先确认 IDE 用的是哪一份 `ssh`、哪一份 `config`，以及它是否能找到 `connect.exe`。在 Git Bash 运行 `cygpath -aw "$(command -v connect.exe)"` 可以查到 Windows 路径。不要为解决 IDE 的路径问题改系统路由。

## 4. 只让某次 HTTP 请求走 VPN

假设 A3 上有一项**已获准访问**的 HTTP 服务，用真实的 URL 替换示例：

```bash
# 两种写法任选一种。代理只作用于这次 curl，不影响其他程序。
curl --noproxy '' -x http://127.0.0.1:8889 http://192.0.2.10:30000/health
curl --noproxy '' -x socks5h://127.0.0.1:1081 http://192.0.2.10:30000/health
```

`--noproxy ''` 避免现有 `NO_PROXY` 规则让这次请求绕过代理。`socks5h` 中的 `h` 表示把域名交给代理端解析，适合内网域名；如果 VPN 没提供对应 DNS，仍需找管理员核对。不要把 `HTTP_PROXY`、`ALL_PROXY` 写进全局环境变量或 `.bashrc`。

## 5. 连不上时，从容器往外查

先把 `TARGET` 换成一台确认可用的机器。下例使用**本教程的 Compose 文件**，从它所在目录执行；已有环境按开头的服务名对照替换 `vpn2`。

```bash
TARGET=192.0.2.10
SSH_PORT=22

# 1. 发布端口是否对应第二条线路？正常应得到 127.0.0.1:1081 和 :8889
docker compose port vpn2 1080
docker compose port vpn2 8888

# 2. UniVPN 有没有建网卡？内网目的地址实际走哪张卡？
docker compose exec -T vpn2 ip -br link
docker compose exec -T vpn2 ip route get "$TARGET"
docker compose exec -T vpn2 ss -ltn '( sport = :1080 or sport = :8888 )'

# 3. 在容器内直接读 SSH 的第一行，不发送密码
docker compose exec -T vpn2 timeout 8 bash -c \
  'set -e; exec 3<>/dev/tcp/$1/$2; IFS= read -r line <&3; printf "%s\n" "$line"' \
  bash "$TARGET" "$SSH_PORT"

# 4. 从 Windows 按指定线路访问同一目标；只测试握手，不提交密码
ssh -v -o BatchMode=yes -o PreferredAuthentications=none -o ConnectTimeout=8 \
  -o 'ProxyCommand=connect -5 -S 127.0.0.1:1081 %h %p' -p "$SSH_PORT" "your_user@$TARGET"
```

第 3 步看到 `SSH-2.0-…` 就表示远端 SSH 服务有响应。第 4 步看到 `Remote protocol version 2.0` 说明**经代理的路径已通**。这条检查没有尝试登录，随后出现未受信任的主机密钥或 `Permission denied` 并不等于 VPN 不通。真正登录用第 3 节的命令。

| 现象 | 下一步 |
| --- | --- |
| noVNC 能打开，但只有 `lo`、`eth0` | 桌面启动了，VPN 还没建好隧道。检查登录状态、验证码、网关和端口。 |
| VPN 有网卡，`1080` 却没监听 | Dante 是容器里的 SOCKS5 服务。它等到指定网卡出现才启动。若 `ip route get` 显示 VPN 网卡实际叫 `ipsec_vnic`，在 `.env` 写 `DANTE_INTERFACE_2=ipsec_vnic`，再只重建第二条线。 |
| `ip route get` 指向 `eth0` 而非 VPN 网卡 | 检查是否选错网关、VPN 是否下发目标网段、Docker 网段是否与目标网段重叠。先别改 Windows 路由。 |
| 容器内就报 `No route to host` 或反复 `TTL exceeded` | **先核对登录网关和端口**，再请管理员检查目标网段的路由及账号权限。改代理端口解决不了上游路由问题。 |
| 容器内能读到 SSH 响应，Windows 不行 | 核对是否混用了不同线路的端口，检查 `ssh -G`、`connect` 路径和 `docker compose port`。Windows 的 `ping`、`Test-NetConnection` 默认不走这个代理。 |
| SOCKS5 通，HTTP 不通 | 检查 `tinyproxy.conf` 的 `Upstream socks5 127.0.0.1:1080`。这里写**容器内部**端口，不是 Windows 的 `1081`。本例日志可用 `docker compose exec -T vpn2 sh -c 'tail -n 15 /tmp/tinyproxy.log'` 查看。 |

**我们实际遇到的一次故障**：UniVPN 显示登录成功，目标路由也指向 `cnem_vnic`，但容器内直连 SSH 报 `No route to host`，同时有网关反复返回 `TTL exceeded`（数据包经过太多跳，可能在绕圈）。对照同事可用的配置后，发现登录的是另一个 VPN 网关。换到正确的网关，容器直连、Windows 经 SOCKS5 和 HTTP CONNECT 三条路径都拿到了 SSH 响应。没有改 Windows 路由，也没换虚拟机。

## 6. 日常管理：只动要改的那条线

```bash
docker compose stop vpn2                    # 暂停第二条线
docker compose start vpn2                   # 启动后到 6902 确认登录状态
docker compose up -d --no-deps vpn2         # 改了 .env 或端口后应用配置
```

`state/vpn2/` 保存客户端配置，不保证登录会话永久有效。重建或停止某个实例会中断经过它的连接，其他实例可以继续使用。不要在只想重连一条线路时执行整个项目的 `docker compose down`。

**验收标准**：两个终端能分别连上各自的目标机；停止其中一条线路后，另一条线路和 Windows 原来的网络仍能工作。做停机验证前，先确认这条线路上没有其他人在用的会话。
