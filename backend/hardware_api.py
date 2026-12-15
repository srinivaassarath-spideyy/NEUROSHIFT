from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
import time

router = APIRouter(prefix="/api/hardware", tags=["hardware"])


class HardwareCommand(BaseModel):
    ice: bool = False
    motor: bool = False
    regen: bool = False
    fallback: bool = False
    mode: str = "UNKNOWN"
    source: str = "NEUROSHIFT"


hardware_state = {
    "device": "ESP32-ECU-MOCK",
    "online": True,
    "type": "SOFTWARE_MOCK",
    "ice": False,
    "motor": False,
    "regen": False,
    "fallback": False,
    "mode": "UNKNOWN",
    "source": "NEUROSHIFT",
    "last_command_timestamp": None,
}


def update_mock_hardware(command: HardwareCommand):
    """
    Internal software-ECU update used by the V6 simulation.
    This avoids an HTTP loopback request from main.py.
    """
    hardware_state["ice"] = command.ice
    hardware_state["motor"] = command.motor
    hardware_state["regen"] = command.regen
    hardware_state["fallback"] = command.fallback
    hardware_state["mode"] = command.mode
    hardware_state["source"] = command.source
    hardware_state["last_command_timestamp"] = time.time()

    return hardware_state


@router.get("/status")
def hardware_status():
    return {
        **hardware_state,
        "timestamp": time.time(),
    }


@router.post("/command")
def hardware_command(command: HardwareCommand):
    hardware_state["ice"] = command.ice
    hardware_state["motor"] = command.motor
    hardware_state["regen"] = command.regen
    hardware_state["fallback"] = command.fallback
    hardware_state["mode"] = command.mode
    hardware_state["source"] = command.source
    hardware_state["last_command_timestamp"] = time.time()

    return {
        "system": "NEUROSHIFT",
        "status": "COMMAND_ACCEPTED",
        "device": hardware_state["device"],
        "hardware": hardware_state,
    }


@router.post("/mock/reset")
def reset_mock_hardware():
    hardware_state["ice"] = False
    hardware_state["motor"] = False
    hardware_state["regen"] = False
    hardware_state["fallback"] = False
    hardware_state["mode"] = "RESET"
    hardware_state["source"] = "NEUROSHIFT"
    hardware_state["last_command_timestamp"] = time.time()

    return {
        "system": "NEUROSHIFT",
        "status": "HARDWARE_RESET",
        "hardware": hardware_state,
    }
