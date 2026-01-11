"""Hardware control tools for maker workflows: SSH, Arduino, GPIO, monitoring."""

import asyncio
import subprocess
import json
from typing import Dict, Any, Optional, List
from pathlib import Path


# SSH Tool Implementation
class SSHTool:
    """SSH remote command execution and file transfer."""

    @staticmethod
    async def execute_command(
        host: str,
        command: str,
        username: str = "pi",
        password: Optional[str] = None,
        key_path: Optional[str] = None,
        port: int = 22,
        timeout: int = 30
    ) -> Dict[str, Any]:
        """
        Execute command on remote host via SSH.

        Args:
            host: Remote hostname or IP
            command: Command to execute
            username: SSH username
            password: SSH password (use key_path for better security)
            key_path: Path to SSH private key
            port: SSH port
            timeout: Command timeout in seconds

        Returns:
            Dict with stdout, stderr, exit_code
        """
        try:
            import paramiko

            # Create SSH client
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            # Connect
            if key_path:
                await asyncio.to_thread(
                    ssh.connect,
                    hostname=host,
                    port=port,
                    username=username,
                    key_filename=key_path,
                    timeout=timeout
                )
            elif password:
                await asyncio.to_thread(
                    ssh.connect,
                    hostname=host,
                    port=port,
                    username=username,
                    password=password,
                    timeout=timeout
                )
            else:
                raise ValueError("Either password or key_path must be provided")

            # Execute command
            stdin, stdout, stderr = await asyncio.to_thread(ssh.exec_command, command)

            # Read output
            stdout_text = await asyncio.to_thread(stdout.read)
            stderr_text = await asyncio.to_thread(stderr.read)
            exit_code = stdout.channel.recv_exit_status()

            ssh.close()

            return {
                "success": True,
                "stdout": stdout_text.decode('utf-8', errors='replace'),
                "stderr": stderr_text.decode('utf-8', errors='replace'),
                "exit_code": exit_code,
                "host": host,
                "command": command
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "host": host,
                "command": command
            }

    @staticmethod
    async def transfer_file(
        host: str,
        local_path: str,
        remote_path: str,
        upload: bool = True,
        username: str = "pi",
        password: Optional[str] = None,
        key_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Transfer file to/from remote host via SFTP.

        Args:
            host: Remote hostname
            local_path: Local file path
            remote_path: Remote file path
            upload: True to upload, False to download
            username: SSH username
            password: SSH password
            key_path: SSH key path

        Returns:
            Transfer result
        """
        try:
            import paramiko

            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            # Connect
            if key_path:
                await asyncio.to_thread(
                    ssh.connect,
                    hostname=host,
                    username=username,
                    key_filename=key_path
                )
            else:
                await asyncio.to_thread(
                    ssh.connect,
                    hostname=host,
                    username=username,
                    password=password
                )

            # SFTP transfer
            sftp = ssh.open_sftp()

            if upload:
                await asyncio.to_thread(sftp.put, local_path, remote_path)
                action = "uploaded"
            else:
                await asyncio.to_thread(sftp.get, remote_path, local_path)
                action = "downloaded"

            sftp.close()
            ssh.close()

            return {
                "success": True,
                "action": action,
                "local_path": local_path,
                "remote_path": remote_path,
                "host": host
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "host": host
            }


# Arduino Tool Implementation
class ArduinoTool:
    """Arduino programming via arduino-cli."""

    @staticmethod
    async def list_boards() -> Dict[str, Any]:
        """
        List connected Arduino boards.

        Returns:
            List of detected boards
        """
        try:
            result = await asyncio.create_subprocess_exec(
                "arduino-cli", "board", "list", "--format", "json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await result.wait_for()
            stdout_text = stdout.decode() if stdout else "{}"

            boards = json.loads(stdout_text)

            return {
                "success": True,
                "boards": boards
            }

        except FileNotFoundError:
            return {
                "success": False,
                "error": "arduino-cli not found. Install from https://arduino.github.io/arduino-cli/"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    @staticmethod
    async def compile_sketch(
        sketch_path: str,
        board: str = "arduino:avr:uno"
    ) -> Dict[str, Any]:
        """
        Compile Arduino sketch.

        Args:
            sketch_path: Path to sketch directory or .ino file
            board: Board FQBN (e.g., "arduino:avr:uno", "arduino:avr:mega")

        Returns:
            Compilation result
        """
        try:
            result = await asyncio.create_subprocess_exec(
                "arduino-cli", "compile",
                "--fqbn", board,
                sketch_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await result.communicate()
            exit_code = result.returncode

            return {
                "success": exit_code == 0,
                "output": stdout.decode() if stdout else "",
                "errors": stderr.decode() if stderr else "",
                "sketch": sketch_path,
                "board": board
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    @staticmethod
    async def upload_sketch(
        sketch_path: str,
        board: str = "arduino:avr:uno",
        port: str = "/dev/ttyUSB0"
    ) -> Dict[str, Any]:
        """
        Upload sketch to Arduino board.

        Args:
            sketch_path: Path to sketch
            board: Board FQBN
            port: Serial port (e.g., /dev/ttyUSB0, /dev/ttyACM0, COM3)

        Returns:
            Upload result
        """
        try:
            result = await asyncio.create_subprocess_exec(
                "arduino-cli", "upload",
                "--fqbn", board,
                "--port", port,
                sketch_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            stdout, stderr = await result.communicate()
            exit_code = result.returncode

            return {
                "success": exit_code == 0,
                "output": stdout.decode() if stdout else "",
                "errors": stderr.decode() if stderr else "",
                "sketch": sketch_path,
                "board": board,
                "port": port
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    @staticmethod
    async def compile_and_upload(
        sketch_path: str,
        board: str = "arduino:avr:uno",
        port: str = "/dev/ttyUSB0"
    ) -> Dict[str, Any]:
        """
        Compile and upload in one step.

        Args:
            sketch_path: Path to sketch
            board: Board FQBN
            port: Serial port

        Returns:
            Result of both operations
        """
        # Compile first
        compile_result = await ArduinoTool.compile_sketch(sketch_path, board)

        if not compile_result["success"]:
            return {
                "success": False,
                "stage": "compile",
                "compile_result": compile_result
            }

        # Upload
        upload_result = await ArduinoTool.upload_sketch(sketch_path, board, port)

        return {
            "success": upload_result["success"],
            "stage": "upload" if upload_result["success"] else "upload_failed",
            "compile_result": compile_result,
            "upload_result": upload_result
        }


# GPIO Tool Implementation
class GPIOTool:
    """Raspberry Pi GPIO control."""

    @staticmethod
    def is_raspberry_pi() -> bool:
        """Check if running on Raspberry Pi."""
        try:
            with open('/proc/cpuinfo', 'r') as f:
                return 'Raspberry Pi' in f.read()
        except:
            return False

    @staticmethod
    async def set_pin(
        pin: int,
        value: bool,
        mode: str = "output"
    ) -> Dict[str, Any]:
        """
        Control GPIO pin.

        Args:
            pin: GPIO pin number (BCM numbering)
            value: True for HIGH, False for LOW
            mode: "output" or "pwm"

        Returns:
            Operation result
        """
        try:
            from gpiozero import OutputDevice, PWMOutputDevice

            if mode == "output":
                device = OutputDevice(pin)
                if value:
                    device.on()
                else:
                    device.off()

                return {
                    "success": True,
                    "pin": pin,
                    "value": value,
                    "mode": mode
                }

            elif mode == "pwm":
                # For PWM, value should be 0.0-1.0
                device = PWMOutputDevice(pin)
                pwm_value = float(value)
                device.value = pwm_value

                return {
                    "success": True,
                    "pin": pin,
                    "pwm_value": pwm_value,
                    "mode": mode
                }

            else:
                return {
                    "success": False,
                    "error": f"Unknown mode: {mode}"
                }

        except ImportError:
            return {
                "success": False,
                "error": "gpiozero not available. Install with: pip install gpiozero"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "pin": pin
            }

    @staticmethod
    async def read_pin(pin: int) -> Dict[str, Any]:
        """
        Read GPIO pin value.

        Args:
            pin: GPIO pin number

        Returns:
            Pin state
        """
        try:
            from gpiozero import InputDevice

            device = InputDevice(pin)
            value = device.is_active

            return {
                "success": True,
                "pin": pin,
                "value": value
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "pin": pin
            }


# System Monitoring Tool
class SystemMonitorTool:
    """System resource monitoring."""

    @staticmethod
    async def get_system_stats() -> Dict[str, Any]:
        """
        Get system resource usage.

        Returns:
            CPU, memory, disk, temperature stats
        """
        try:
            import psutil

            # CPU
            cpu_percent = psutil.cpu_percent(interval=0.5)
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()

            # Memory
            mem = psutil.virtual_memory()

            # Disk
            disk = psutil.disk_usage('/')

            # Network
            net_io = psutil.net_io_counters()

            # Temperature (Raspberry Pi specific)
            temp_c = await SystemMonitorTool._get_temperature()

            return {
                "success": True,
                "cpu": {
                    "percent": cpu_percent,
                    "cores": cpu_count,
                    "frequency_mhz": cpu_freq.current if cpu_freq else None
                },
                "memory": {
                    "total_gb": mem.total / (1024 ** 3),
                    "used_gb": mem.used / (1024 ** 3),
                    "available_gb": mem.available / (1024 ** 3),
                    "percent": mem.percent
                },
                "disk": {
                    "total_gb": disk.total / (1024 ** 3),
                    "used_gb": disk.used / (1024 ** 3),
                    "free_gb": disk.free / (1024 ** 3),
                    "percent": disk.percent
                },
                "network": {
                    "bytes_sent_mb": net_io.bytes_sent / (1024 ** 2),
                    "bytes_recv_mb": net_io.bytes_recv / (1024 ** 2)
                },
                "temperature_c": temp_c
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    @staticmethod
    async def _get_temperature() -> Optional[float]:
        """Get CPU temperature (Raspberry Pi)."""
        try:
            # Try Raspberry Pi thermal zone
            with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
                temp = float(f.read().strip()) / 1000.0
                return temp
        except:
            # Try psutil (works on some systems)
            try:
                import psutil
                temps = psutil.sensors_temperatures()
                if 'cpu_thermal' in temps:
                    return temps['cpu_thermal'][0].current
            except:
                pass
        return None

    @staticmethod
    async def get_process_info(name: str) -> Dict[str, Any]:
        """
        Get information about a specific process.

        Args:
            name: Process name

        Returns:
            Process information
        """
        try:
            import psutil

            processes = []
            for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent']):
                if name.lower() in proc.info['name'].lower():
                    processes.append(proc.info)

            return {
                "success": True,
                "process_name": name,
                "matches": processes,
                "count": len(processes)
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


# Tool wrapper functions for Claude Agent SDK MCP integration
# These will be decorated with @tool when integrated with claude_provider.py

async def ssh_execute_tool(
    host: str,
    command: str,
    username: str = "pi",
    password: Optional[str] = None,
    key_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Execute command on remote host via SSH.

    Use this tool to run commands on remote Raspberry Pis, servers, or IoT devices.

    Args:
        host: Remote hostname or IP address
        command: Shell command to execute
        username: SSH username (default: pi)
        password: SSH password (optional, key_path preferred)
        key_path: Path to SSH private key file (optional)

    Returns:
        Command output, errors, and exit code
    """
    return await SSHTool.execute_command(host, command, username, password, key_path)


async def arduino_upload_tool(
    sketch_path: str,
    board: str = "arduino:avr:uno",
    port: str = "/dev/ttyUSB0"
) -> Dict[str, Any]:
    """
    Compile and upload Arduino sketch to connected board.

    Use this tool to program Arduino microcontrollers with user's code.

    Args:
        sketch_path: Path to Arduino sketch directory or .ino file
        board: Board type (default: arduino:avr:uno)
               Common values: arduino:avr:uno, arduino:avr:mega, arduino:avr:nano
        port: Serial port (default: /dev/ttyUSB0)
              Find with: arduino-cli board list

    Returns:
        Compilation and upload results
    """
    return await ArduinoTool.compile_and_upload(sketch_path, board, port)


async def gpio_control_tool(
    pin: int,
    value: bool,
    mode: str = "output"
) -> Dict[str, Any]:
    """
    Control Raspberry Pi GPIO pins.

    Use this tool to control electronics connected to GPIO pins.

    Args:
        pin: GPIO pin number (BCM numbering, e.g., 17, 18, 27)
        value: True for ON/HIGH, False for OFF/LOW (or 0.0-1.0 for PWM)
        mode: "output" for digital, "pwm" for PWM control

    Returns:
        Pin control result
    """
    return await GPIOTool.set_pin(pin, value, mode)


async def system_status_tool() -> Dict[str, Any]:
    """
    Get system resource usage and health metrics.

    Use this tool to check CPU, memory, disk, temperature, and network stats.

    Returns:
        Complete system statistics
    """
    return await SystemMonitorTool.get_system_stats()


# Export all tools
__all__ = [
    "SSHTool",
    "ArduinoTool",
    "GPIOTool",
    "SystemMonitorTool",
    "ssh_execute_tool",
    "arduino_upload_tool",
    "gpio_control_tool",
    "system_status_tool"
]
