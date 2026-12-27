using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;

class NexArmToRM65Launcher
{
    private const string RootDir = @"E:\rm65";

    static double ReadDoubleWithDefault(string prompt, double defaultVal, double minVal, double maxVal)
    {
        while (true)
        {
            Console.Write(prompt);
            string input = Console.ReadLine();
            if (input == null) return defaultVal;
            input = input.Trim();
            if (input.Length == 0) return defaultVal;

            double val;
            if (double.TryParse(input, NumberStyles.Float, CultureInfo.InvariantCulture, out val))
            {
                if (val >= minVal && val <= maxVal)
                    return val;
                Console.WriteLine("  [提示] 请输入 {0} ~ {1} 之间的数值。", minVal, maxVal);
            }
            else
            {
                Console.WriteLine("  [提示] 输入格式无效，请输入数字（或直接回车使用默认值 {0}）。", defaultVal);
            }
        }
    }

    static string ReadStringWithDefault(string prompt, string defaultVal)
    {
        Console.Write(prompt);
        string input = Console.ReadLine();
        if (input == null) return defaultVal;
        input = input.Trim();
        return input.Length == 0 ? defaultVal : input;
    }

    static void RunPython(string scriptPath, string extraArgs)
    {
        if (!File.Exists(scriptPath))
        {
            Console.WriteLine("\n[错误] 找不到脚本文件: " + scriptPath);
            return;
        }

        string args = string.IsNullOrEmpty(extraArgs)
            ? "\"" + scriptPath + "\""
            : "\"" + scriptPath + "\" " + extraArgs;

        Console.WriteLine("\n--------------------------------------------------------------------");
        Console.WriteLine("  正在启动: python " + args);
        Console.WriteLine("--------------------------------------------------------------------\n");

        var psi = new ProcessStartInfo
        {
            FileName = "python",
            Arguments = args,
            WorkingDirectory = RootDir,
            UseShellExecute = false,
        };
        psi.EnvironmentVariables["PYTHONUTF8"] = "1";

        try
        {
            using (Process p = Process.Start(psi))
            {
                if (p != null)
                {
                    p.WaitForExit();
                    Console.WriteLine("\n[完成] 进程已退出，返回码: " + p.ExitCode);
                }
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine("\n[启动失败] 无法调用 python: " + ex.Message);
            Console.WriteLine("请确认 python 已加入系统 PATH。");
        }
    }

    static void Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        Console.InputEncoding = Encoding.UTF8;
        Console.Title = "NexArm -> RM65 真机遥操作启动器";

        while (true)
        {
            Console.WriteLine();
            Console.WriteLine("====================================================================");
            Console.WriteLine("         NexArm -> RM65-BI 真机遥操作启动器");
            Console.WriteLine("====================================================================");
            Console.WriteLine("  [1] 阶段二 6-DOF 空间遥操作 —— 真机联动 (启动同步 NexArm 位置) [主推]");
            Console.WriteLine("  [2] 阶段二 6-DOF 空间遥操作 —— 真机联动 (原地锚定起步)");
            Console.WriteLine("  [3] 阶段二 6-DOF 空间遥操作 —— 安全干跑 (--dry-run, 不动真机)");
            Console.WriteLine("  [4] 阶段一 关节直连遥操作   —— 真机联动 (nexarm_to_rm65.py)");
            Console.WriteLine("  [5] 阶段一 查看对零状态     —— (nexarm_to_rm65.py --status)");
            Console.WriteLine("  [6] 重新标定 J1 角度区间    —— (calibrate_j1.py)");
            Console.WriteLine("  [9] 紧急停止 RM65           —— (stop_rm65.py)");
            Console.WriteLine("  [0] 退出");
            Console.WriteLine("====================================================================");

            string choice = ReadStringWithDefault("请选择功能编号 (直接回车默认 1): ", "1");
            if (choice == "0" || choice.Equals("q", StringComparison.OrdinalIgnoreCase))
            {
                break;
            }

            string stage2Script = Path.Combine(RootDir, "nexarm_cartesian_teleop.py");
            string stage1Script = Path.Combine(RootDir, "nexarm_to_rm65.py");

            if (choice == "1" || choice == "2" || choice == "3" || choice == "4")
            {
                bool isLive = (choice != "3");
                double defSpeed = 20.0;
                double defAccel = (choice == "4") ? 35.0 : 30.0;

                Console.WriteLine();
                double maxSpeed = ReadDoubleWithDefault(
                    string.Format("请输入 RM65 最大角速度 (°/s) [回车默认 {0}]: ", defSpeed),
                    defSpeed, 1.0, 120.0
                );
                double maxAccel = ReadDoubleWithDefault(
                    string.Format("请输入 RM65 最大角加速度 (°/s²) [回车默认 {0}]: ", defAccel),
                    defAccel, 1.0, 200.0
                );

                if (isLive && (maxSpeed > 45.0 || maxAccel > 60.0))
                {
                    Console.WriteLine("\n  [安全提醒] 当前真机参数较高（速度 {0}°/s，加速度 {1}°/s²），请确保机械臂周围完全净空！", maxSpeed, maxAccel);
                    string ok = ReadStringWithDefault("  确认继续使用该参数？(输入 y 确认，其他键返回菜单): ", "n");
                    if (!ok.Equals("y", StringComparison.OrdinalIgnoreCase))
                        continue;
                }

                string port = ReadStringWithDefault("请输入 NexArm 串口 [回车默认 COM4]: ", "COM4");
                string ip = ReadStringWithDefault("请输入 RM65 IP [回车默认 192.168.31.18]: ", "192.168.31.18");
                string commonArgs = string.Format(
                    CultureInfo.InvariantCulture,
                    "--port {0} --ip {1} --max-speed {2} --max-accel {3}",
                    port, ip, maxSpeed, maxAccel
                );

                if (isLive)
                {
                    Console.WriteLine("\n  [急停提示] 运行中随时拍【空格 / ESC / q / Ctrl+C】毫秒级停机！");
                }

                if (choice == "1")
                {
                    RunPython(stage2Script, "--live " + commonArgs);
                }
                else if (choice == "2")
                {
                    RunPython(stage2Script, "--live --no-init-sync " + commonArgs);
                }
                else if (choice == "3")
                {
                    RunPython(stage2Script, "--dry-run " + commonArgs);
                }
                else
                {
                    RunPython(stage1Script, "--live " + commonArgs);
                }
            }
            else if (choice == "5")
            {
                RunPython(stage1Script, "--status");
            }
            else if (choice == "6")
            {
                RunPython(Path.Combine(RootDir, "calibrate_j1.py"), "");
            }
            else if (choice == "9")
            {
                RunPython(Path.Combine(RootDir, "stop_rm65.py"), "");
            }
            else
            {
                Console.WriteLine("  [提示] 无效编号，请重新选择。");
                continue;
            }

            Console.Write("\n按回车键返回主菜单...");
            Console.ReadLine();
        }
    }
}
