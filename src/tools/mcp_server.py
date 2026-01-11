"""MCP tool server for Claude Agent SDK with custom voice agent tools."""

from datetime import datetime
import ast
import operator
from typing import Dict, Any, Optional


# Tool implementations (will be decorated with @tool when SDK is imported)

async def quit_agent_impl(farewell_message: str) -> Dict[str, Any]:
    """
    Gracefully exit the voice agent.

    Args:
        farewell_message: A friendly goodbye message to speak before exiting

    Returns:
        Dict with status and message
    """
    return {
        "status": "exiting",
        "message": farewell_message,
        "timestamp": datetime.now().isoformat()
    }


async def get_current_time_impl() -> Dict[str, Any]:
    """
    Get the current date and time.

    Returns:
        Dict with formatted time information
    """
    now = datetime.now()
    return {
        "timestamp": now.isoformat(),
        "formatted": now.strftime("%A, %B %d, %Y at %I:%M %p"),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "timezone": now.astimezone().tzname()
    }


async def calculate_impl(expression: str) -> Dict[str, Any]:
    """
    Perform safe mathematical calculations.

    Supports basic arithmetic operations: +, -, *, /, ** (power)

    Args:
        expression: Mathematical expression to evaluate (e.g., "2 + 2 * 3")

    Returns:
        Dict with result or error
    """
    try:
        # Safe evaluation using AST
        allowed_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,  # Unary minus
        }

        def eval_expr(node):
            if isinstance(node, ast.Num):  # Python 3.7 and below
                return node.n
            elif isinstance(node, ast.Constant):  # Python 3.8+
                if isinstance(node.value, (int, float)):
                    return node.value
                raise ValueError("Only numeric constants allowed")
            elif isinstance(node, ast.BinOp):
                left = eval_expr(node.left)
                right = eval_expr(node.right)
                op_type = type(node.op)
                if op_type not in allowed_operators:
                    raise ValueError(f"Operator {op_type.__name__} not allowed")
                return allowed_operators[op_type](left, right)
            elif isinstance(node, ast.UnaryOp):
                operand = eval_expr(node.operand)
                op_type = type(node.op)
                if op_type not in allowed_operators:
                    raise ValueError(f"Operator {op_type.__name__} not allowed")
                return allowed_operators[op_type](operand)
            else:
                raise ValueError(f"Unsupported expression type: {type(node).__name__}")

        tree = ast.parse(expression, mode='eval')
        result = eval_expr(tree.body)

        return {
            "expression": expression,
            "result": result,
            "success": True
        }

    except ZeroDivisionError:
        return {
            "expression": expression,
            "error": "Division by zero",
            "success": False
        }
    except Exception as e:
        return {
            "expression": expression,
            "error": str(e),
            "success": False
        }


async def interrupt_agent_impl() -> Dict[str, Any]:
    """
    Interrupt the current agent response.

    This tool is called automatically when the user starts speaking
    during an agent response.

    Returns:
        Dict with interruption status
    """
    return {
        "status": "interrupted",
        "message": "Agent response interrupted by user",
        "timestamp": datetime.now().isoformat()
    }


# Function to create MCP server (will be called by ClaudeProvider)
def create_voice_mcp_server(enable_hardware_tools: bool = False):
    """
    Create MCP server with voice agent tools for Claude SDK.

    This function is called when the Claude SDK is available.
    It wraps the tool implementations with the @tool decorator.

    Args:
        enable_hardware_tools: Whether to enable hardware tools (SSH, Arduino, GPIO, monitoring)

    Returns:
        MCP server instance with registered tools
    """
    try:
        from claude_agent_sdk import create_sdk_mcp_server, tool

        # Wrap implementations with @tool decorator
        @tool
        async def quit_agent(farewell_message: str) -> dict:
            """
            Gracefully exit the voice agent.

            Use this tool when the user says goodbye, quit, exit, stop, or wants to end the conversation.

            Args:
                farewell_message: A friendly goodbye message to speak before exiting
            """
            return await quit_agent_impl(farewell_message)

        @tool
        async def get_current_time() -> dict:
            """
            Get the current date and time.

            Returns the current timestamp in various formats including ISO format,
            human-readable format, date, time, and timezone.
            """
            return await get_current_time_impl()

        @tool
        async def calculate(expression: str) -> dict:
            """
            Perform mathematical calculations.

            Supports basic arithmetic operations: addition (+), subtraction (-),
            multiplication (*), division (/), and exponentiation (**).

            Args:
                expression: Mathematical expression to evaluate (e.g., "2 + 2 * 3", "10 ** 2")

            Returns:
                Calculation result or error message
            """
            return await calculate_impl(expression)

        @tool
        async def interrupt_agent() -> dict:
            """
            Interrupt the current agent response.

            This tool is automatically called when the user starts speaking during
            an agent response, allowing for natural conversation interruptions.
            """
            return await interrupt_agent_impl()

        # Base tools list
        tools_list = [quit_agent, get_current_time, calculate, interrupt_agent]

        # Add hardware tools if enabled
        if enable_hardware_tools:
            from .hardware_tools import (
                ssh_execute_tool,
                arduino_upload_tool,
                gpio_control_tool,
                system_status_tool
            )

            @tool
            async def ssh_execute(
                host: str,
                command: str,
                username: str = "pi",
                password: Optional[str] = None,
                key_path: Optional[str] = None,
                port: int = 22
            ) -> dict:
                """
                Execute a command on a remote host via SSH.

                Use this to run commands on remote devices like Raspberry Pis, servers,
                or other networked computers.

                Args:
                    host: Remote host IP address or hostname
                    command: Shell command to execute
                    username: SSH username (default: pi)
                    password: SSH password (optional if using key-based auth)
                    key_path: Path to SSH private key file (optional)
                    port: SSH port (default: 22)

                Returns:
                    Command output with stdout, stderr, and exit code
                """
                return await ssh_execute_tool(host, command, username, password, key_path, port)

            @tool
            async def arduino_upload(
                sketch_path: str,
                board: str = "arduino:avr:uno",
                port: str = "/dev/ttyUSB0"
            ) -> dict:
                """
                Compile and upload an Arduino sketch to a connected board.

                Use this to program Arduino devices when user wants to upload code,
                flash firmware, or program a microcontroller.

                Args:
                    sketch_path: Path to Arduino sketch directory or .ino file
                    board: Board type (e.g., "arduino:avr:uno", "arduino:avr:nano")
                    port: Serial port (e.g., "/dev/ttyUSB0", "COM3")

                Returns:
                    Compilation and upload status
                """
                return await arduino_upload_tool(sketch_path, board, port)

            @tool
            async def gpio_control(
                pin: int,
                value: bool,
                mode: str = "output",
                pwm_frequency: Optional[int] = None,
                pwm_duty_cycle: Optional[float] = None
            ) -> dict:
                """
                Control Raspberry Pi GPIO pins.

                Use this to control hardware connected to GPIO pins like LEDs, relays,
                motors, or other electronic components.

                Args:
                    pin: GPIO pin number (BCM numbering)
                    value: Pin value (True/False for digital, 0.0-1.0 for PWM)
                    mode: Pin mode ("output", "pwm")
                    pwm_frequency: PWM frequency in Hz (for PWM mode)
                    pwm_duty_cycle: PWM duty cycle 0.0-1.0 (for PWM mode)

                Returns:
                    GPIO operation status
                """
                return await gpio_control_tool(pin, value, mode, pwm_frequency, pwm_duty_cycle)

            @tool
            async def system_status() -> dict:
                """
                Get current system status and resource usage.

                Use this to check CPU usage, memory, disk space, temperature,
                and network statistics of the device.

                Returns:
                    System metrics including CPU, memory, disk, temperature, and network
                """
                return await system_status_tool()

            # Add hardware tools to the list
            tools_list.extend([ssh_execute, arduino_upload, gpio_control, system_status])

        # Create and return MCP server
        return create_sdk_mcp_server(
            name="voice-agent-tools",
            version="1.0.0",
            tools=tools_list
        )

    except ImportError as e:
        raise ImportError(
            "Claude Agent SDK not available. Install with: pip install claude-agent-sdk"
        ) from e


# Export tool implementations for non-SDK providers
__all__ = [
    "create_voice_mcp_server",
    "quit_agent_impl",
    "get_current_time_impl",
    "calculate_impl",
    "interrupt_agent_impl",
]
