using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;

class DigitalTwinLauncher
{
    private const string RootDir = @"E:\rm65";
    private const string DtDir = @"E:\rm65\digital_twin";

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
        Console.Title = "NexArm + RM65-B 双臂数字孪生启动器";

        while (true)
        {
            Console.WriteLine();
            Console.WriteLine("====================================================================");
            Console.WriteLine("    NexArm + RM65-B + BrainCo Revo 2 双臂数字孪生启动器");
            Console.WriteLine("====================================================================");
            Console.WriteLine("  [1] 纯离线手动滑条联动 (interactive)                [默认推荐]");
            Console.WriteLine("  [2] 纯离线自动演示动画 (demo)");
            Console.WriteLine("  [3] 虚拟 NexArm -> 真机 RM65 安全桥接 (原地锚定起步, 最安全)");
            Console.WriteLine("  [4] 虚拟 NexArm -> 真机 RM65 安全桥接 (启动同步虚拟姿态)");
            Console.WriteLine("  [5] 校准虚拟 NexArm J6 扳机范围");
            Console.WriteLine("  [6] 校准虚拟 NexArm 启动姿势");
            Console.WriteLine("  [7] 运行离线全链路与安全锁死自检 (--selftest)");
            Console.WriteLine("  [0] 退出");
            Console.WriteLine("====================================================================");

            string choice = ReadStringWithDefault("请选择功能编号 (直接回车默认 1): ", "1");
            if (choice == "0" || choice.Equals("q", StringComparison.OrdinalIgnoreCase))
            {
                break;
            }

            string twinScript = Path.Combine(DtDir, "dual_arm_twin.py");
            if (choice == "1" || choice == "2" || choice == "3" || choice == "4")
            {
                bool isLive = (choice == "3" || choice == "4");
                double defSpeed = (choice == "2") ? 50.0 : 20.0;
                double defAccel = (choice == "2") ? 90.0 : 30.0;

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
                    Console.WriteLine("\n  [安全提醒] 当前真机参数较高（速度 {0}°/s，加速度 {1}°/s²），建议首次测试 <= 20°/s, 30°/s²！", maxSpeed, maxAccel);
                    string ok = ReadStringWithDefault("  确认继续使用该参数？(输入 y 确认，其他键返回菜单): ", "n");
                    if (!ok.Equals("y", StringComparison.OrdinalIgnoreCase))
                        continue;
                }

                string modeArg = (choice == "2") ? "--mode demo" : "--mode interactive";
                string speedArgs = string.Format(
                    CultureInfo.InvariantCulture,
                    "--max-speed {0} --max-accel {1}",
                    maxSpeed, maxAccel
                );

                if (isLive)
                {
                    string ip = ReadStringWithDefault("请输入真机 RM65 IP [回车默认 192.168.31.18]: ", "192.168.31.18");
                    string syncFlag = (choice == "3") ? " --no-init-sync" : "";
                    Console.WriteLine("\n  [急停提示] 运行中拍【空格 / ESC / q / Ctrl+C】或关闭 MuJoCo 窗口立即急停！");
                    RunPython(twinScript, modeArg + " " + speedArgs + " --bridge-live --ip " + ip + syncFlag);
                }
                else
                {
                    RunPython(twinScript, modeArg + " " + speedArgs);
                }
            }
            else if (choice == "5")
            {
                RunPython(Path.Combine(DtDir, "calibrate_mujoco_j6.py"), "");
            }
            else if (choice == "6")
            {
                RunPython(Path.Combine(DtDir, "calibrate_mujoco_start_pose.py"), "");
            }
            else if (choice == "7")
            {
                RunPython(twinScript, "--selftest");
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
