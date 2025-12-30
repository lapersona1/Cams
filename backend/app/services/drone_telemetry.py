from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

NATS_SERVER = "nats://ec2-tailscale-bridge:4222"
NATS_SUBJECT = "drone_state.>"
NATS_LIDAR_SUBJECT = "drone_lidar.>"

TELEMETRY_STALE_THRESHOLD = 30


@dataclass
class DroneTelemetry:
    system_id: str
    timestamp: float = 0.0
    
    altitude_m: Optional[float] = None
    altitude_ft: Optional[float] = None
    latitude_deg: Optional[float] = None
    longitude_deg: Optional[float] = None
    
    temperature_c: Optional[float] = None
    temperature_f: Optional[float] = None
    humidity_pct: Optional[float] = None
    pressure_pa: Optional[float] = None
    
    lidar_distance_m: Optional[float] = None
    lidar_distance_ft: Optional[float] = None
    lidar_timestamp: float = 0.0
    
    flight_mode: str = "UNKNOWN"
    battery_pct: Optional[float] = None
    is_armed: bool = False
    
    def is_stale(self) -> bool:
        if self.timestamp == 0:
            return True
        age = datetime.now().timestamp() - self.timestamp
        return age > TELEMETRY_STALE_THRESHOLD
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "system_id": self.system_id,
            "timestamp": self.timestamp,
            "altitude_m": self.altitude_m,
            "altitude_ft": self.altitude_ft,
            "latitude_deg": self.latitude_deg,
            "longitude_deg": self.longitude_deg,
            "temperature_c": self.temperature_c,
            "temperature_f": self.temperature_f,
            "humidity_pct": self.humidity_pct,
            "pressure_pa": self.pressure_pa,
            "lidar_distance_m": self.lidar_distance_m,
            "lidar_distance_ft": self.lidar_distance_ft,
            "lidar_timestamp": self.lidar_timestamp,
            "flight_mode": self.flight_mode,
            "battery_pct": self.battery_pct,
            "is_armed": self.is_armed,
            "stale": self.is_stale(),
        }


class DroneTelemetryService:
    
    def __init__(self):
        self._telemetry: Dict[str, DroneTelemetry] = {}
        self._lock = threading.Lock()
        self._running = False
        self._connected = False
        self._error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._message_count = 0
        self._reconnects = 0
        self._last_msg_ts: Optional[float] = None
    
    def get_telemetry(self, drone_id: str) -> Optional[DroneTelemetry]:
        if drone_id.startswith("el-"):
            system_id = drone_id[3:].lstrip("0") or "0"
        else:
            system_id = drone_id.lstrip("0") or "0"
        
        with self._lock:
            for key in [system_id, system_id.zfill(3), drone_id]:
                if key in self._telemetry:
                    return self._telemetry[key]
            return None
    
    def get_all_telemetry(self) -> Dict[str, DroneTelemetry]:
        with self._lock:
            return dict(self._telemetry)
    
    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "connected": self._connected,
                "mode": "nats",
                "server": NATS_SERVER,
                "subject": NATS_SUBJECT,
                "error": self._error,
                "drone_count": len(self._telemetry),
                "drones": list(self._telemetry.keys()),
                "message_count": self._message_count,
                "reconnects": self._reconnects,
                "last_message_ts": self._last_msg_ts,
                "last_message_age": (time.time() - self._last_msg_ts) if self._last_msg_ts else None,
            }
    
    def _update_telemetry_from_state(self, system_id: str, state: Dict[str, Any]):
        timestamp = datetime.now().timestamp()
        
        with self._lock:
            if system_id not in self._telemetry:
                self._telemetry[system_id] = DroneTelemetry(system_id=system_id)
            
            telem = self._telemetry[system_id]
            telem.timestamp = timestamp
            
            position = state.get("position") or state
            if position:
                telem.altitude_m = position.get("relative_altitude_m") or position.get("altitude_m")
                if telem.altitude_m is not None:
                    telem.altitude_ft = telem.altitude_m * 3.28084
                telem.latitude_deg = position.get("latitude_deg")
                telem.longitude_deg = position.get("longitude_deg")
            
            pdb = state.get("pdb_data") or state.get("pdb") or {}
            if pdb:
                temp1 = pdb.get("sht_temperature_c_1")
                temp2 = pdb.get("sht_temperature_c_2")
                if temp1 is not None and temp2 is not None:
                    telem.temperature_c = (temp1 + temp2) / 2
                elif temp1 is not None:
                    telem.temperature_c = temp1
                elif temp2 is not None:
                    telem.temperature_c = temp2
                
                if telem.temperature_c is not None:
                    telem.temperature_f = telem.temperature_c * 9/5 + 32
                
                hum1 = pdb.get("humidity_pct_1") or pdb.get("humidity_1")
                hum2 = pdb.get("humidity_pct_2") or pdb.get("humidity_2")
                if hum1 is not None and hum2 is not None:
                    telem.humidity_pct = (hum1 + hum2) / 2
                elif hum1 is not None:
                    telem.humidity_pct = hum1
                elif hum2 is not None:
                    telem.humidity_pct = hum2
                
                press1 = pdb.get("pressure_pa_1") or pdb.get("pressure_1")
                press2 = pdb.get("pressure_pa_2") or pdb.get("pressure_2")
                if press1 is not None and press2 is not None:
                    telem.pressure_pa = (press1 + press2) / 2
                elif press1 is not None:
                    telem.pressure_pa = press1
                elif press2 is not None:
                    telem.pressure_pa = press2
            
            telem.flight_mode = state.get("flight_mode", "UNKNOWN")
            telem.is_armed = state.get("is_armed", False)
            
            battery = state.get("battery") or {}
            if battery:
                telem.battery_pct = battery.get("remaining_percent") or battery.get("remaining")
    
    def _update_lidar_data(self, hostname: str, data: Dict[str, Any]):
        timestamp = datetime.now().timestamp()
        
        system_id = hostname
        if hostname.startswith("el-"):
            system_id = hostname[3:].lstrip("0") or "0"
        
        distance_m = data.get("distance_m")
        if distance_m is None:
            return
        
        with self._lock:
            if system_id not in self._telemetry:
                self._telemetry[system_id] = DroneTelemetry(system_id=system_id)
            
            telem = self._telemetry[system_id]
            telem.lidar_distance_m = distance_m
            telem.lidar_distance_ft = distance_m * 3.28084
            telem.lidar_timestamp = timestamp
            
            if telem.timestamp == 0:
                telem.timestamp = timestamp
    
    async def _nats_loop(self):
        try:
            import nats
        except ImportError:
            self._error = "nats-py not installed"
            logger.error("nats-py package not installed")
            return
        
        reconnect_delay = 1.0

        while self._running:
            logger.info(f"Connecting to NATS at {NATS_SERVER} (reconnect #{self._reconnects})")
            try:
                nc = await nats.connect(NATS_SERVER)
                logger.info(f"Connected to NATS at {NATS_SERVER}")
                
                with self._lock:
                    self._connected = True
                    self._error = None
                
                async def message_handler(msg):
                    try:
                        import json
                        data = json.loads(msg.data.decode())
                        
                        subject_parts = msg.subject.split(".")
                        if len(subject_parts) == 3 and subject_parts[0] == "drone_state":
                            system_id = subject_parts[2]
                        else:
                            system_id = data.get("system_id", "unknown")
                        
                        system_id = str(system_id).lstrip("0") or "0"
                        
                        self._update_telemetry_from_state(system_id, data)
                        self._message_count += 1
                        self._last_msg_ts = time.time()
                        
                        if self._message_count <= 5 or self._message_count % 200 == 0:
                            logger.info(f"NATS msg #{self._message_count}: subject={msg.subject}, system_id={system_id}")
                            
                    except Exception as e:
                        logger.error(f"Error processing NATS message: {e}")
                
                sub = await nc.subscribe(NATS_SUBJECT, cb=message_handler)
                logger.info(f"Subscribed to {NATS_SUBJECT}")
                
                async def lidar_message_handler(msg):
                    try:
                        import json
                        data = json.loads(msg.data.decode())
                        
                        subject_parts = msg.subject.split(".")
                        if len(subject_parts) >= 2 and subject_parts[0] == "drone_lidar":
                            hostname = subject_parts[1]
                        else:
                            hostname = data.get("hostname", "unknown")
                        
                        self._update_lidar_data(hostname, data)
                        
                        if self._message_count % 100 == 0:
                            distance = data.get("distance_m", "?")
                            logger.info(f"LIDAR msg: hostname={hostname}, distance={distance}m")
                            
                    except Exception as e:
                        logger.error(f"Error processing LIDAR message: {e}")
                
                lidar_sub = await nc.subscribe(NATS_LIDAR_SUBJECT, cb=lidar_message_handler)
                logger.info(f"Subscribed to {NATS_LIDAR_SUBJECT}")
                
                while self._running and not nc.is_closed:
                    await asyncio.sleep(1)
                
                await sub.unsubscribe()
                await lidar_sub.unsubscribe()
                await nc.close()
                with self._lock:
                    self._connected = False
                    self._error = "Disconnected"
                logger.warning("NATS disconnected")

            except Exception as e:
                error_msg = str(e)
                logger.error(f"NATS connection error: {error_msg}")
                with self._lock:
                    self._connected = False
                    self._error = error_msg

            self._reconnects += 1
            sleep_time = min(reconnect_delay, 10.0)
            await asyncio.sleep(sleep_time)
            reconnect_delay = min(reconnect_delay * 1.5, 10.0)
    
    def _run_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._nats_loop())
        except Exception as e:
            logger.error(f"Telemetry thread error: {e}")
            with self._lock:
                self._error = str(e)
        finally:
            loop.close()
    
    def start(self):
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Drone telemetry service started")
    
    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Drone telemetry service stopped")


_service: Optional[DroneTelemetryService] = None


def get_telemetry_service() -> DroneTelemetryService:
    global _service
    if _service is None:
        _service = DroneTelemetryService()
        _service.start()
    return _service

