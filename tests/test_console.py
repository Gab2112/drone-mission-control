import asyncio
from pathlib import Path

from src.drone_mission_control import main as package_main
from src.utils import mcp_flight_demo
from src.utils.console import get_script_printer


def test_get_script_printer_prefixes_with_brackets(capsys):
    log = get_script_printer(Path("src/utils/example_script.py"))
    log("hello", "world")
    log()
    captured = capsys.readouterr().out.splitlines()
    assert captured == [
        "[example_script.py] hello world",
        "[example_script.py]",
    ]


def test_package_entrypoint_prefixes_output(capsys):
    package_main()
    out = capsys.readouterr().out.strip()
    assert out.startswith("[drone_mission_control] ")


def test_mcp_flight_demo_all_lines_prefixed(capsys):
    asyncio.run(mcp_flight_demo.run_demo("mock"))
    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert lines
    assert all(line.startswith("[mcp_flight_demo.py] ") for line in lines)
