import os
from datetime import datetime
from zoneinfo import ZoneInfo


def today():
    return datetime.now(ZoneInfo(os.environ.get("WARDROBE_TIMEZONE", "Asia/Ho_Chi_Minh"))).date()
