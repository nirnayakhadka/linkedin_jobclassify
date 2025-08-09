import logging
import time
import psutil
import threading
from datetime import datetime
from typing import Dict, Any
import json

class SystemMonitor:
    def __init__(self, log_interval: int = 60):
        self.logger = logging.getLogger(__name__)
        self.log_interval = log_interval
        self.monitoring = False
    
    def get_system_metrics(self) -> Dict[str, Any]:
        return {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_percent': psutil.disk_usage('/').percent
        }