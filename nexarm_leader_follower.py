#!/usr/bin/env python3
"""
NexArm 主从实时联动脚本（示教臂 Leader -> 从臂 Follower）
- 示教臂（默认 COM4 @ 115200）：读取 `[Teach] Pos: p1 p2 p3 p4 p5 p6`
- 从臂（默认 COM3 @ 1000000）：发送原厂 `CMD_PC_SYNC_TEACH (69)` 帧
  从臂固件会自动完成原厂映射（含 ID2 反向与 ID6 握把扳机 -> 夹爪映射）。
- 内置 50 Hz 平滑插值与启动温柔慢速过渡，防止上电猛甩。
"""

import argparse
import re
import struct
import sys
import threading
import time

import serial

CMD_FIRMWARE_VERSION_CHECK = 1
CMD_SET_TORQUE = 61
CMD_PC_SYNC_TEACH = 69

TEACH_RE = re.compile(
    r"\[Teach\]\s*Pos:\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)"
)


def build_packet(cmd: int, args: bytes = b"", dev_id: int = 0xFF) -> bytes:
    length = 2 + len(args)
    body = bytes([dev_id, length, cmd]) + args
    checksum = (~sum(body)) & 0xFF
    return b"\xFF\xFF" + body + bytes([checksum])


def clamp_int16(v: float) -> int:
    iv = int(round(v))
    return max(-32768, min(32767, iv))


class LeaderReader:
    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self._lock = threading.Lock()
        self._latest = None
        self._rx_count = 0
        self._stop = threading.Event()
        self._ser = None
        self._thread = None

    def start(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=0.1)
        self._ser.setDTR(False)
        self._ser.setRTS(False)
        self._ser.reset_input_buffer()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        buf = ""
        while not self._stop.is_set():
            try:
                raw = self._ser.read(self._ser.in_waiting or 1)
                if not raw:
                    continue
                buf += raw.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    m = TEACH_RE.search(line)
                    if m:
                        pos = [int(m.group(i)) for i in range(1, 7)]
                        with self._lock:
                            self._latest = pos
                            self._rx_count += 1
            except Exception:
                if self._stop.is_set():
                    break
                time.sleep(0.02)

    def get_latest(self):
        with self._lock:
            return (list(self._latest) if self._latest is not None else None), self._rx_count

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="NexArm 主从实时联动 (COM4 -> COM3)")
    parser.add_argument("--leader-port", default="COM4", help="示教臂串口 (默认 COM4)")
    parser.add_argument("--leader-baud", type=int, default=115200, help="示教臂波特率 (默认 115200)")
    parser.add_argument("--follower-port", default="COM3", help="从臂串口 (默认 COM3)")
    parser.add_argument("--follower-baud", type=int, default=1000000, help="从臂波特率 (默认 1000000)")
    parser.add_argument("--hz", type=float, default=50.0, help="下发平滑频率 (默认 50 Hz)")
    parser.add_argument("--alpha", type=float, default=0.18, help="平滑滤波系数 0.05~1.0 (默认 0.18，越小越柔和)")
    parser.add_argument("--soft-start-sec", type=float, default=2.0, help="启动慢速对齐时长秒数 (默认 2.0)")
    parser.add_argument("--soft-speed", type=int, default=800, help="启动慢速对齐速度参数 (默认 800)")
    parser.add_argument("--run-speed", type=int, default=0, help="正常跟随速度参数 (0 表示固件默认高速)")
    parser.add_argument("--duration", type=float, default=0.0, help="运行时长秒数 (0 表示一直运行直到 Ctrl+C)")
    args = parser.parse_args()

    print(f"[1/3] 打开示教臂 {args.leader_port} @ {args.leader_baud} ...")
    leader = LeaderReader(args.leader_port, args.leader_baud)
    leader.start()

    print(f"[2/3] 打开从臂 {args.follower_port} @ {args.follower_baud} ...")
    follower = serial.Serial(args.follower_port, args.follower_baud, timeout=0.2)
    follower.setDTR(False)
    follower.setRTS(False)
    time.sleep(0.1)
    follower.reset_input_buffer()

    # 检查从臂固件心跳
    follower.write(build_packet(CMD_FIRMWARE_VERSION_CHECK))
    time.sleep(0.15)
    resp = follower.read(follower.in_waiting)
    if resp:
        print(f"      从臂在线响应正常 ({len(resp)} bytes)")
    else:
        print("      [警告] 从臂未返回心跳，请检查电源开关与串口号！")

    # 等待示教臂首帧数据
    print("[3/3] 等待示教臂首帧数据...")
    t_wait = time.monotonic()
    pos = None
    while time.monotonic() - t_wait < 5.0:
        pos, _ = leader.get_latest()
        if pos is not None:
            break
        time.sleep(0.05)

    if pos is None:
        print("[错误] 5 秒内未收到示教臂 [Teach] Pos 数据，退出！")
        leader.close()
        follower.close()
        sys.exit(1)

    # 开启从臂舵机扭矩
    follower.write(build_packet(CMD_SET_TORQUE, bytes([1])))
    time.sleep(0.05)

    smoothed = [float(x) for x in pos]
    dt = 1.0 / max(args.hz, 5.0)
    t_start = time.monotonic()
    last_print = 0.0

    print("\n=== 主从实时联动已启动！按 Ctrl+C 停止 ===")
    print(f"启动前 {args.soft_start_sec:.1f}s 为温柔对齐阶段 (speed={args.soft_speed})...\n")

    try:
        while True:
            t_now = time.monotonic()
            elapsed = t_now - t_start
            if args.duration > 0 and elapsed >= args.duration:
                print("\n达到预设运行时长，正常结束。")
                break

            target, rx_cnt = leader.get_latest()
            if target is not None:
                for i in range(6):
                    smoothed[i] += args.alpha * (target[i] - smoothed[i])

                speed = args.soft_speed if elapsed < args.soft_start_sec else args.run_speed
                payload = struct.pack(
                    "<6hh",
                    *(clamp_int16(v) for v in smoothed),
                    clamp_int16(speed),
                )
                follower.write(build_packet(CMD_PC_SYNC_TEACH, payload))

                if t_now - last_print >= 0.25:
                    phase = "温柔对齐" if elapsed < args.soft_start_sec else "实时跟随"
                    vals = " ".join(f"{int(round(v)):4d}" for v in smoothed)
                    print(
                        f"\r[{phase}] rx={rx_cnt:4d} | Pos(1~5+爪6): {vals}   ",
                        end="",
                        flush=True,
                    )
                    last_print = t_now

            sleep_left = dt - (time.monotonic() - t_now)
            if sleep_left > 0:
                time.sleep(sleep_left)
    except KeyboardInterrupt:
        print("\n\n收到 Ctrl+C，已停止主从联动。")
    finally:
        leader.close()
        follower.close()


if __name__ == "__main__":
    main()
