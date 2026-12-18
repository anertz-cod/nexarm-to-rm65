#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# NexArm 机械臂数据读取与录制工具（增强引导版）
# ---------------------------------------------------------------------------
# 功能亮点：
#   1. 直接运行 `python nexarm_read.py`（不带参数）进入中文交互式向导，一步步选串口、模式和保存文件
#   2. 支持命令行全参数运行，运行过程在 stderr 持续给出状态提示、异常排查建议和实时进度
#   3. 四种采集/调试模式：
#        stream  —— 持续读取串口文本，解析 [Teach] Pos / Joy 日志，可保存六轴 CSV
#        poll    —— 主动定时轮询真实关节角度(65)，自动解码并保存六轴 CSV
#        query   —— 单次查询：版本(1)、电池电压(2)、真实关节角度(65)，收到完整帧立即返回
#        monitor —— 原样打印十六进制和文本，排查串口到底在发什么（支持 --seconds 0 一直监控）
#   4. 串口自动识别（--port auto）、CSV 防误覆盖 & 定期刷盘、流式半包拼接、严格自检
#
# 常用示例：
#   python nexarm_read.py                                      # 进入交互式引导菜单
#   python nexarm_read.py --port COM4 --mode stream --seconds 0 --interval 2
#   python nexarm_read.py --port auto --mode stream --seconds 0 --csv joints.csv
#   python nexarm_read.py --port auto --mode poll --hz 10 --seconds 0 --csv joints.csv
#   python nexarm_read.py --port auto --mode query
#   python nexarm_read.py --port auto --mode monitor --seconds 5
#   python nexarm_read.py --selftest
# ---------------------------------------------------------------------------

import argparse
import csv
import datetime
import json
import os
import re
import struct
import sys
import time

# ---------------------------------------------------------------------------
# 优先加载同目录 _pylibs 里的 pyserial，免全局 pip install
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_LIBS = os.path.join(_HERE, "_pylibs")
if os.path.isdir(_LOCAL_LIBS) and _LOCAL_LIBS not in sys.path:
    sys.path.insert(0, _LOCAL_LIBS)

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


def require_pyserial():
    """真正需要操作串口时再检查 pyserial，确保 --help 和 --selftest 在未安装依赖时也能运行。"""
    if serial is None or list_ports is None:
        sys.stderr.write(
            "缺少串口库 pyserial。\n"
            "  方式一: pip install pyserial\n"
            "  方式二: 把 pyserial 解压到本脚本同目录的 _pylibs 文件夹里\n"
        )
        raise SystemExit(2)

# ---------------------------------------------------------------------------
# 协议常量（来自出厂固件源码 Global.h）
# ---------------------------------------------------------------------------
CMD_VERSION = 1
CMD_BATTERY = 2
CMD_REAL_JOINTS = 65
CMD_NAMES = {
    CMD_VERSION: "固件版本",
    CMD_BATTERY: "电池电压",
    CMD_REAL_JOINTS: "真实关节角度",
}
HEADER = b"\xff\xff"


def info(msg: str):
    """把面向用户的提示统一输出到 stderr，不影响 stdout 的 JSONL 数据流。"""
    print(msg, file=sys.stderr, flush=True)


def checksum(payload: bytes) -> int:
    """固件校验算法：各项字节和按位取反，保留低 8 位。"""
    return (~sum(payload)) & 0xFF


def build_frame(dev_id: int, cmd: int, args: bytes = b"") -> bytes:
    """组一帧：FF FF id length cmd args checksum"""
    body = bytes([dev_id & 0xFF, (2 + len(args)) & 0xFF, cmd & 0xFF]) + args
    return HEADER + body + bytes([checksum(body)])


def parse_frames_stream(buf: bytes):
    """
    流式解析缓冲区里的所有合法帧，返回 (frames, remainder)：
      - frames: [(dev_id, cmd, args), ...]
      - remainder: 末尾可能尚未收全的半包字节，供下次 read() 拼接
    """
    frames = []
    i = 0
    n = len(buf)
    while i + 5 <= n:
        if buf[i] != 0xFF or buf[i + 1] != 0xFF:
            i += 1
            continue
        dev_id = buf[i + 2]
        length = buf[i + 3]
        if length < 2:
            i += 1
            continue
        end = i + 4 + length
        if end > n:
            # 帧头合法但数据还没收齐，保留从 i 开始的尾部等待下一包
            return frames, buf[i:]
        cmd = buf[i + 4]
        args = buf[i + 5:end - 1]
        got = buf[end - 1]
        expect = checksum(buf[i + 2:end - 1])
        if got == expect:
            frames.append((dev_id, cmd, args))
            i = end
        else:
            i += 1

    # 保留末尾可能构成半个帧头（如单个 0xFF）或不足 5 字节的片段
    tail = buf[i:]
    if len(tail) > 4:
        tail = tail[-4:]
    return frames, tail


def parse_frames(buf: bytes):
    """兼容旧接口：只返回解析出的帧列表。"""
    frames, _ = parse_frames_stream(buf)
    return frames


def decode_frame_args(cmd: int, args: bytes) -> dict:
    """尝试按常见固件格式解码协议帧参数，同时保留原始 hex 供核对。"""
    decoded = {}
    if cmd == CMD_BATTERY and len(args) == 2:
        raw_u16 = struct.unpack("<H", args)[0]
        decoded["raw_u16_le"] = raw_u16
        decoded["volts_est"] = round(raw_u16 / 1000.0, 3)
    elif cmd == CMD_REAL_JOINTS and len(args) == 12:
        decoded["joints_i16_le"] = list(struct.unpack("<6h", args))
        decoded["joints_u16_le"] = list(struct.unpack("<6H", args))
    elif cmd == CMD_VERSION and args:
        if all(32 <= b <= 126 for b in args):
            decoded["version_ascii"] = args.decode("ascii")
        else:
            decoded["version_bytes"] = list(args)
    return decoded


# ---------------------------------------------------------------------------
# 文本流解析
# ---------------------------------------------------------------------------
RE_TEACH = re.compile(r"\[Teach\]\s*Pos:\s*([-\d\s]+)")
RE_JOY = re.compile(r"Joy:\s*X=([-\d.]+)\s*Y=([-\d.]+)\s*Z=([-\d.]+)")


def parse_text_line(line: str):
    """把一行串口日志解析成结构化字典，空行返回 None。"""
    line = line.strip()
    if not line:
        return None

    m = RE_TEACH.search(line)
    if m:
        vals = m.group(1).split()
        if len(vals) >= 6:
            try:
                joints = [int(v) for v in vals[:6]]
                return {"kind": "teach", "joints": joints, "raw": line}
            except ValueError:
                return {"kind": "teach_incomplete", "raw": line}
        return {"kind": "teach_incomplete", "raw": line}

    m = RE_JOY.search(line)
    if m:
        return {
            "kind": "joy",
            "joy": {
                "x": float(m.group(1)),
                "y": float(m.group(2)),
                "z": float(m.group(3)),
            },
            "raw": line,
        }

    return {"kind": "log", "raw": line}


# ---------------------------------------------------------------------------
# 串口发现与打开
# ---------------------------------------------------------------------------
def list_port_details():
    """返回 [(device, description), ...] 列表。"""
    if list_ports is None:
        return []
    return [(p.device, p.description or "未知设备") for p in list_ports.comports()]


def format_ports(ports) -> str:
    if not ports:
        return "  （未检测到任何可用串口）"
    return "\n".join(f"  - {dev}: {desc}" for dev, desc in ports)


def resolve_port(port_arg: str) -> str:
    """支持 --port auto 自动挑选串口，找不到时给出清晰提示。"""
    if port_arg.lower() != "auto":
        return port_arg

    ports = list_port_details()
    if not ports:
        info("[错误] 未检测到任何串口设备。")
        info("[提示] 请检查机械臂是否已通电并通过 USB 数据线连接到电脑（部分充电线无法通信）。")
        raise SystemExit(1)

    if len(ports) == 1:
        dev, desc = ports[0]
        info(f"[自动识别] 检测到唯一串口：{dev} ({desc})")
        return dev

    # 多个串口时优先匹配常见 USB 转串口芯片
    keywords = ("ch340", "ch341", "cp210", "ftdi", "usb-serial", "usb serial", "esp32", "jtag")
    matched = [p for p in ports if any(k in p[1].lower() for k in keywords)]
    if len(matched) == 1:
        dev, desc = matched[0]
        info(f"[自动识别] 从多个串口中匹配到机械臂串口：{dev} ({desc})")
        return dev

    info("[提示] 检测到多个串口，无法自动确定哪一个是机械臂：")
    info(format_ports(ports))
    info("[建议] 请用 --port 指定具体串口，例如：python nexarm_read.py --port " + ports[0][0])
    raise SystemExit(1)


def open_port(port: str, baud: int):
    """打开串口，不拉高 DTR/RTS，避免触发目标板复位。"""
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.bytesize = serial.EIGHTBITS
    ser.parity = serial.PARITY_NONE
    ser.stopbits = serial.STOPBITS_ONE
    ser.timeout = 0.2
    ser.write_timeout = 1
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


def emit(obj, as_json=True):
    if as_json:
        print(json.dumps(obj, ensure_ascii=False), flush=True)
    else:
        print(obj.get("raw", json.dumps(obj, ensure_ascii=False)), flush=True)


# ---------------------------------------------------------------------------
# CSV 安全写入（防误覆盖 + 定期刷盘）
# ---------------------------------------------------------------------------
class SafeJointCsvWriter:
    def __init__(self, path: str, append: bool = False, overwrite: bool = False):
        self.path = self._resolve_path(path, append, overwrite)
        mode = "a" if append else "w"
        need_header = (not append) or (not os.path.exists(self.path)) or (os.path.getsize(self.path) == 0)
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(self.path, mode, encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        if need_header:
            self._writer.writerow([
                "unix_time", "elapsed_s",
                "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
            ])
            self._file.flush()
        self._since_flush = 0
        self._last_flush = time.monotonic()

    @staticmethod
    def _resolve_path(path: str, append: bool, overwrite: bool) -> str:
        if append or overwrite or not os.path.exists(path):
            return path
        root, ext = os.path.splitext(path)
        idx = 1
        while True:
            candidate = f"{root}_{idx}{ext or '.csv'}"
            if not os.path.exists(candidate):
                info(f"[提示] 目标文件 {path} 已存在，为防止覆盖已自动改存为：{candidate}")
                return candidate
            idx += 1

    def write_row(self, unix_time: float, elapsed_s: float, joints):
        self._writer.writerow([unix_time, round(elapsed_s, 3)] + list(joints))
        self._since_flush += 1
        now = time.monotonic()
        if self._since_flush >= 20 or (now - self._last_flush) >= 1.0:
            self._file.flush()
            self._since_flush = 0
            self._last_flush = now

    def close(self):
        if self._file:
            self._file.flush()
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# 模式实现
# ---------------------------------------------------------------------------
def mode_stream(ser, seconds, as_json, csv_path, append=False, overwrite=False, interval=0.0):
    interval = max(0.0, float(interval or 0.0))
    dur_txt = "持续运行（按 Ctrl+C 停止）" if seconds <= 0 else f"运行 {seconds} 秒（可按 Ctrl+C 提前停止）"
    iv_txt = f" | 采样间隔 {interval:g} 秒（实时排空缓冲取最新帧）" if interval > 0 else ""
    info(f"[stream] 已连接 {ser.port} @ {ser.baudrate} | {dur_txt}{iv_txt}")
    csv_sink = SafeJointCsvWriter(csv_path, append=append, overwrite=overwrite) if csv_path else None
    if csv_sink:
        info(f"[stream] 六轴位置将实时保存到：{os.path.abspath(csv_sink.path)}")

    t_start = time.monotonic()
    last_report = t_start
    report_period = max(10.0, interval * 5.0) if interval > 0 else 5.0
    next_emit_t = None
    total_lines = 0
    raw_teach_count = 0
    teach_count = 0
    incomplete_count = 0
    warned_no_data = False
    warned_no_teach = False

    try:
        while seconds <= 0 or (time.monotonic() - t_start) < seconds:
            raw = ser.readline()
            now = time.monotonic()
            elapsed = now - t_start

            if not raw:
                if not warned_no_data and total_lines == 0 and elapsed >= 3.0:
                    warned_no_data = True
                    info(
                        "[提示] 已等待 3 秒仍未收到任何串口数据，建议检查：\n"
                        "       1) 机械臂是否已开机；2) 波特率是否正确（默认 115200）；\n"
                        "       3) 若机械臂不主动发日志，可改用 --mode poll 或先用 --mode query 测试。"
                    )
                continue

            line = raw.decode("ascii", errors="replace")
            item = parse_text_line(line)
            if not item:
                continue

            total_lines += 1
            now_wall = round(time.time(), 3)
            item["t"] = now_wall
            item["elapsed_s"] = round(elapsed, 3)

            kind = item.get("kind")
            if kind == "teach":
                raw_teach_count += 1
                should_emit = (interval <= 0.0) or (next_emit_t is None) or (now >= next_emit_t)
                if should_emit:
                    emit(item, as_json)
                    teach_count += 1
                    if csv_sink:
                        csv_sink.write_row(now_wall, elapsed, item["joints"])
                    if interval > 0.0:
                        if next_emit_t is None:
                            next_emit_t = now + interval
                        else:
                            next_emit_t += interval
                            if next_emit_t <= now:
                                next_emit_t = now + interval
            elif kind == "teach_incomplete":
                incomplete_count += 1
                if interval <= 0.0:
                    emit(item, as_json)
            else:
                if interval <= 0.0:
                    emit(item, as_json)

            if not warned_no_teach and raw_teach_count == 0 and total_lines >= 5 and elapsed >= 5.0:
                warned_no_teach = True
                info(
                    "[提示] 已收到串口文本，但尚未发现 [Teach] Pos: 示教位置行。\n"
                    "       请确认机械臂是否处于示教模式，或改用 --mode poll 主动轮询关节角度。"
                )

            if (now - last_report) >= report_period:
                last_report = now
                info(
                    f"[stream] 已运行 {elapsed:.1f}s | 已输出记录: {teach_count} 帧"
                    + (f"（底层共收到 {raw_teach_count} 帧）" if interval > 0 else "")
                    + f" | 截断帧: {incomplete_count}"
                )
    finally:
        elapsed = time.monotonic() - t_start
        if csv_sink:
            saved_path = os.path.abspath(csv_sink.path)
            csv_sink.close()
            info(f"[stream] 已保存 CSV：{saved_path}（共 {teach_count} 条位置记录）")
        info(
            f"[stream] 结束，总耗时 {elapsed:.1f}s，共解析 {teach_count} 帧有效位置"
            + (f"（另有 {incomplete_count} 帧不完整）" if incomplete_count else "")
        )


def query_once(ser, cmd: int, dev_id: int = 0xFF, timeout: float = 0.8):
    """发送单条查询帧，收到匹配的合法回包后立即提前返回，不再干等超时。"""
    frame = build_frame(dev_id, cmd)
    ser.reset_input_buffer()
    ser.write(frame)
    ser.flush()

    deadline = time.monotonic() + timeout
    buf = b""
    text = ""
    found_frames = []
    remainder = b""

    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if not chunk:
            continue
        buf += chunk
        text += chunk.decode("ascii", errors="replace")
        new_frames, remainder = parse_frames_stream(remainder + chunk)
        if new_frames:
            found_frames.extend(new_frames)
            if any(c == cmd for _, c, _ in new_frames):
                # 收到目标命令的完整合法回包，立即结束等待
                break

    return frame, buf, text, found_frames


def mode_query(ser, timeout_each=0.8):
    info(f"[query] 已连接 {ser.port} @ {ser.baudrate}，开始依次查询：固件版本 / 电池电压 / 真实关节角度")
    queries = [
        (CMD_VERSION, "固件版本"),
        (CMD_BATTERY, "电池电压"),
        (CMD_REAL_JOINTS, "真实关节角度"),
    ]
    responded = 0
    for cmd, name in queries:
        sent_frame, buf, text, frames = query_once(ser, cmd, timeout=timeout_each)
        parsed_list = []
        for d, c, a in frames:
            entry = {
                "id": f"0x{d:02X}",
                "cmd": c,
                "data_len": len(a),
                "data_hex": a.hex(" ").upper(),
            }
            decoded = decode_frame_args(c, a)
            if decoded:
                entry["decoded"] = decoded
            parsed_list.append(entry)

        print(json.dumps({
            "cmd_name": name,
            "sent": sent_frame.hex(" ").upper(),
            "raw_hex": buf.hex(" ").upper(),
            "raw_text": text.replace("\n", "\\n")[:300],
            "frames": parsed_list,
        }, ensure_ascii=False), flush=True)

        if frames:
            responded += 1
            summary = parsed_list[0].get("decoded") or parsed_list[0]["data_hex"] or "空参数"
            info(f"[query] {name}: 收到有效回包 -> {summary}")
        elif buf:
            info(f"[query] {name}: 收到 {len(buf)} 字节，但未解析出协议帧（可能只返回了文本日志，见上方 raw_text）")
        else:
            info(f"[query] {name}: 无回应（超时 {timeout_each}s）")
        time.sleep(0.15)

    if responded == 0:
        info(
            "[提示] 三条查询均未收到有效协议回包，常见原因：\n"
            "       1) 波特率不匹配；2) 机械臂当前模式屏蔽了串口查询；3) 可先用 --mode monitor 查看原始数据。"
        )


def mode_poll(ser, seconds, hz, as_json, csv_path, append=False, overwrite=False):
    hz = max(0.2, min(hz, 50.0))
    interval = 1.0 / hz
    timeout_each = min(0.5, max(0.15, interval * 0.8))
    dur_txt = "持续轮询（按 Ctrl+C 停止）" if seconds <= 0 else f"轮询 {seconds} 秒（可按 Ctrl+C 提前停止）"
    info(f"[poll] 已连接 {ser.port} @ {ser.baudrate} | 频率 {hz:.1f} Hz | {dur_txt}")

    csv_sink = SafeJointCsvWriter(csv_path, append=append, overwrite=overwrite) if csv_path else None
    if csv_sink:
        info(f"[poll] 解码后的六轴数据将保存到：{os.path.abspath(csv_sink.path)}")

    t_start = time.monotonic()
    last_report = t_start
    ok_count = 0
    miss_streak = 0
    warned_miss = False
    warned_len = False

    try:
        while seconds <= 0 or (time.monotonic() - t_start) < seconds:
            loop_t0 = time.monotonic()
            _, buf, _, frames = query_once(ser, CMD_REAL_JOINTS, timeout=timeout_each)
            now_wall = round(time.time(), 3)
            elapsed = time.monotonic() - t_start

            matched = [f for f in frames if f[1] == CMD_REAL_JOINTS]
            if matched:
                miss_streak = 0
                dev_id, cmd, args = matched[0]
                decoded = decode_frame_args(cmd, args)
                item = {
                    "kind": "poll_joints",
                    "t": now_wall,
                    "elapsed_s": round(elapsed, 3),
                    "id": f"0x{dev_id:02X}",
                    "data_len": len(args),
                    "data_hex": args.hex(" ").upper(),
                }
                if "joints_i16_le" in decoded:
                    item["joints_i16"] = decoded["joints_i16_le"]
                    item["joints_u16"] = decoded["joints_u16_le"]
                    ok_count += 1
                    if csv_sink:
                        csv_sink.write_row(now_wall, elapsed, decoded["joints_i16_le"])
                else:
                    if not warned_len:
                        warned_len = True
                        info(
                            f"[提示] 收到 CMD=65 回包，但参数长度为 {len(args)} 字节（非标准 12 字节 6×int16），\n"
                            f"       已保留 data_hex 供确认格式：{args.hex(' ').upper()}"
                        )
                emit(item, as_json)
            else:
                miss_streak += 1
                if not warned_miss and miss_streak >= 3:
                    warned_miss = True
                    info(
                        "[提示] 连续 3 次查询真实关节角度均未收到有效协议帧。\n"
                        "       建议先运行 --mode query 或 --mode monitor 确认设备回包格式。"
                    )

            now = time.monotonic()
            if (now - last_report) >= 5.0:
                last_report = now
                info(f"[poll] 已运行 {elapsed:.1f}s | 成功记录 {ok_count} 帧 | 按 Ctrl+C 停止")

            sleep_left = interval - (time.monotonic() - loop_t0)
            if sleep_left > 0:
                time.sleep(sleep_left)
    finally:
        elapsed = time.monotonic() - t_start
        if csv_sink:
            saved_path = os.path.abspath(csv_sink.path)
            csv_sink.close()
            info(f"[poll] 已保存 CSV：{saved_path}（共 {ok_count} 条记录）")
        info(f"[poll] 结束，总耗时 {elapsed:.1f}s，共成功采集 {ok_count} 帧。")


def mode_monitor(ser, seconds=5):
    dur_txt = "持续监控（按 Ctrl+C 停止）" if seconds <= 0 else f"监控 {seconds} 秒（可按 Ctrl+C 提前停止）"
    info(f"[monitor] 已连接 {ser.port} @ {ser.baudrate} | {dur_txt}")
    t_start = time.monotonic()
    total_bytes = 0
    packet_count = 0
    warned_no_data = False

    try:
        while seconds <= 0 or (time.monotonic() - t_start) < seconds:
            data = ser.read(ser.in_waiting or 1)
            elapsed = time.monotonic() - t_start
            if not data:
                if not warned_no_data and total_bytes == 0 and elapsed >= 3.0:
                    warned_no_data = True
                    info("[提示] 3 秒内未收到任何字节，请检查机械臂供电、串口号和波特率。")
                continue

            total_bytes += len(data)
            packet_count += 1
            ts = time.time()
            hexs = data.hex(" ").upper()
            txt = data.decode("ascii", errors="replace")
            print(json.dumps({
                "t": round(ts, 3),
                "elapsed_s": round(elapsed, 3),
                "bytes": len(data),
                "hex": hexs[:400],
                "text": txt.replace("\n", "\\n").replace("\r", "\\r")[:300],
            }, ensure_ascii=False), flush=True)
    finally:
        elapsed = time.monotonic() - t_start
        info(f"[monitor] 结束，耗时 {elapsed:.1f}s，共收到 {packet_count} 包 / {total_bytes} 字节。")


# ---------------------------------------------------------------------------
# 交互式使用向导（直接运行脚本不带参数时启动）
# ---------------------------------------------------------------------------
def interactive_wizard():
    info("=" * 60)
    info("  NexArm 机械臂数据读取工具 — 交互式引导")
    info("  （随时可按 Ctrl+C 退出；也可以直接用命令行参数跳过向导）")
    info("=" * 60)

    info("\n请选择要执行的操作：")
    info("  1. [stream]   持续读取示教日志 [Teach] Pos 并记录 6 轴位置（推荐：示教模式用）")
    info("  2. [poll]     主动定时轮询真实关节角度并记录 CSV（推荐：不主动发日志时用）")
    info("  3. [query]    单次查询机械臂状态（固件版本 / 电池电压 / 关节角度）")
    info("  4. [monitor]  原样监控串口收发数据（排查连接和协议用）")
    info("  5. [selftest] 不接硬件，运行离线自检")

    mode_map = {"1": "stream", "2": "poll", "3": "query", "4": "monitor", "5": "selftest"}
    choice = input("\n请输入序号 [默认 1]: ").strip() or "1"
    mode = mode_map.get(choice, "stream")

    if mode == "selftest":
        return argparse.Namespace(
            port="auto", baud=115200, mode="stream", seconds=10,
            interval=0.0, hz=10.0, csv="", append=False, overwrite=False,
            text=False, selftest=True, interactive=False,
        )

    # 选择串口
    ports = list_port_details()
    info("\n当前检测到的串口：")
    if ports:
        for idx, (dev, desc) in enumerate(ports, 1):
            info(f"  {idx}. {dev} ({desc})")
        default_port = ports[0][0]
        p_in = input(f"\n请输入串口序号或名称 [默认 1 ({default_port})，也可输 auto]: ").strip()
        if not p_in:
            port = default_port
        elif p_in.isdigit() and 1 <= int(p_in) <= len(ports):
            port = ports[int(p_in) - 1][0]
        else:
            port = p_in
    else:
        info("  （未检测到串口，请先插好数据线后再输入串口号）")
        port = input("\n请输入串口号 [默认 COM3]: ").strip() or "COM3"

    baud_in = input("请输入波特率 [默认 115200]: ").strip()
    baud = int(baud_in) if baud_in.isdigit() else 115200

    seconds = 10.0
    interval = 0.0
    hz = 10.0
    csv_path = ""

    if mode in ("stream", "poll", "monitor"):
        sec_in = input("运行时长（秒，输入 0 表示一直运行直到按 Ctrl+C）[默认 0]: ").strip()
        if sec_in == "":
            seconds = 0.0
        else:
            try:
                seconds = float(sec_in)
            except ValueError:
                seconds = 0.0

    if mode == "stream":
        iv_in = input("读取间隔（秒，输入 2 表示每 2 秒读一次最新位置，0 为每帧都读）[默认 2]: ").strip()
        if iv_in == "":
            interval = 2.0
        else:
            try:
                interval = max(0.0, float(iv_in))
            except ValueError:
                interval = 2.0

    if mode == "poll":
        hz_in = input("轮询频率 Hz（每秒采集次数，范围 0.2~50）[默认 10]: ").strip()
        if hz_in:
            try:
                hz = float(hz_in)
            except ValueError:
                hz = 10.0

    if mode in ("stream", "poll"):
        default_csv = f"joints_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        save_in = input(f"是否保存六轴数据到 CSV？直接回车保存到 {default_csv}，输入 n 不保存: ").strip()
        if save_in.lower() in ("n", "no", "否"):
            csv_path = ""
        elif save_in == "":
            csv_path = default_csv
        else:
            csv_path = save_in

    # 打印等价命令行，方便下次一键执行
    cmd_parts = ["python", os.path.basename(__file__), "--port", port, "--baud", str(baud), "--mode", mode]
    if mode in ("stream", "poll", "monitor"):
        cmd_parts += ["--seconds", str(int(seconds) if seconds.is_integer() else seconds)]
    if mode == "stream" and interval > 0:
        cmd_parts += ["--interval", str(int(interval) if interval.is_integer() else interval)]
    if mode == "poll":
        cmd_parts += ["--hz", str(hz)]
    if csv_path:
        cmd_parts += ["--csv", csv_path]
    info("\n[提示] 下次可直接运行以下命令跳过向导：")
    info("  " + " ".join(cmd_parts) + "\n")

    return argparse.Namespace(
        port=port, baud=baud, mode=mode, seconds=seconds,
        interval=interval, hz=hz, csv=csv_path, append=False, overwrite=False,
        text=False, selftest=False, interactive=False,
    )


# ---------------------------------------------------------------------------
# 自检：不接硬件也能验证解析、半包拼接与解码逻辑
# ---------------------------------------------------------------------------
def selftest():
    print("== 1. 文本解析断言 ==")
    r1 = parse_text_line("[Teach] Pos: 1246 1293 3884 765 933 817")
    assert r1 == {"kind": "teach", "joints": [1246, 1293, 3884, 765, 933, 817], "raw": "[Teach] Pos: 1246 1293 3884 765 933 817"}
    r2 = parse_text_line("[Teach] Pos: 1001 653 968 1565 1\r\n")
    assert r2["kind"] == "teach_incomplete"
    r3 = parse_text_line("Joy: X=100.0 Y=0.0 Z=20.0")
    assert r3["kind"] == "joy" and r3["joy"] == {"x": 100.0, "y": 0.0, "z": 20.0}
    r4 = parse_text_line("[FW] ESP32=1.0.2 AT32=1.0.2")
    assert r4["kind"] == "log"
    for r in (r1, r2, r3, r4):
        print(" ", json.dumps(r, ensure_ascii=False))

    print("\n== 2. 帧构造与回环解析断言 ==")
    for name, cmd in [("版本", CMD_VERSION), ("电压", CMD_BATTERY), ("角度", CMD_REAL_JOINTS)]:
        f = build_frame(0xFF, cmd)
        parsed = parse_frames(f)
        assert parsed == [(0xFF, cmd, b"")], f"{name} 帧解析失败"
        print(f"  {name}: {f.hex(' ').upper()} -> OK")

    print("\n== 3. 半包拼接与参数解码断言 ==")
    bat_frame = build_frame(0x5A, CMD_BATTERY, struct.pack("<H", 2860))
    joints_frame = build_frame(0x5A, CMD_REAL_JOINTS, struct.pack("<6h", 100, 200, 300, -400, 500, 600))
    stream_bytes = b"noise" + bat_frame + joints_frame
    # 故意从中间拆成两半，验证流式半包拼接
    part1, part2 = stream_bytes[:10], stream_bytes[10:]
    f1, rem = parse_frames_stream(part1)
    f2, rem = parse_frames_stream(rem + part2)
    all_frames = f1 + f2
    assert len(all_frames) == 2
    bat_dec = decode_frame_args(CMD_BATTERY, all_frames[0][2])
    jnt_dec = decode_frame_args(CMD_REAL_JOINTS, all_frames[1][2])
    assert bat_dec["raw_u16_le"] == 2860 and bat_dec["volts_est"] == 2.86
    assert jnt_dec["joints_i16_le"] == [100, 200, 300, -400, 500, 600]
    print("  电池解码:", bat_dec)
    print("  关节解码:", jnt_dec)

    print("\n[自检通过] 文本解析、帧校验、半包拼接与参数解码全部正常。")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def build_arg_parser():
    ap = argparse.ArgumentParser(
        description="NexArm 机械臂数据读取与录制工具（不带参数直接运行将启动交互式引导）",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--port", default="auto", help="串口号，如 COM3；默认 auto 自动检测")
    ap.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    ap.add_argument(
        "--mode",
        choices=["stream", "poll", "query", "monitor"],
        default="stream",
        help=(
            "运行模式：\n"
            "  stream  - 监听示教日志 [Teach] Pos / Joy（默认）\n"
            "  poll    - 主动定时轮询真实关节角度(65)并解码\n"
            "  query   - 单次查询版本、电压、真实关节角度\n"
            "  monitor - 原样打印十六进制和文本"
        ),
    )
    ap.add_argument("--seconds", type=float, default=10, help="运行秒数，0 表示一直运行（默认 10）")
    ap.add_argument("--interval", type=float, default=0.0, help="stream 模式采样间隔秒数，如 2 表示每 2 秒输出最新一帧（默认 0 不限流）")
    ap.add_argument("--hz", type=float, default=10.0, help="poll 模式轮询频率 Hz（默认 10）")
    ap.add_argument("--csv", default="", help="把六轴关节数据保存为 CSV 文件")
    ap.add_argument("--append", action="store_true", help="向已有 CSV 文件追加数据")
    ap.add_argument("--overwrite", action="store_true", help="允许直接覆盖已有 CSV 文件")
    ap.add_argument("--text", action="store_true", help="输出原始文本而不是 JSON")
    ap.add_argument("--selftest", action="store_true", help="不接硬件，自检解析与解码逻辑")
    ap.add_argument("--interactive", action="store_true", help="强制启动交互式引导菜单")
    return ap


def main():
    ap = build_arg_parser()
    # 没有任何命令行参数且处于交互终端时，自动进入引导菜单
    if len(sys.argv) == 1 and sys.stdin.isatty():
        try:
            args = interactive_wizard()
        except KeyboardInterrupt:
            info("\n已取消。")
            return
    else:
        args = ap.parse_args()
        if args.interactive:
            try:
                args = interactive_wizard()
            except KeyboardInterrupt:
                info("\n已取消。")
                return

    if args.selftest:
        selftest()
        return

    require_pyserial()
    port = resolve_port(args.port)
    as_json = not args.text

    try:
        ser = open_port(port, args.baud)
    except serial.SerialException as e:
        ports = list_port_details()
        info(f"[错误] 打开串口 {port} 失败：{e}")
        info("当前可用串口：")
        info(format_ports(ports))
        info("[排查提示] 1) 若提示拒绝访问/被占用，请先关闭官方上位机或串口助手；2) 确认串口号无误。")
        raise SystemExit(1)

    try:
        if args.mode == "stream":
            mode_stream(
                ser, args.seconds, as_json, args.csv,
                append=args.append, overwrite=args.overwrite, interval=args.interval,
            )
        elif args.mode == "poll":
            mode_poll(ser, args.seconds, args.hz, as_json, args.csv, append=args.append, overwrite=args.overwrite)
        elif args.mode == "query":
            mode_query(ser)
        else:
            mode_monitor(ser, args.seconds)
    except KeyboardInterrupt:
        info("\n[提示] 收到 Ctrl+C，已安全停止。")
    finally:
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
