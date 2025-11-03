# db.py
from pymongo import MongoClient
from datetime import datetime

from config import MONGO_URI, MONGO_DB, MONGO_COLLECTION

class PlateDB:
    def __init__(self, uri=MONGO_URI, db_name=MONGO_DB, collection_name=MONGO_COLLECTION):
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.col = self.db[collection_name]
        # ensure index for quick duplicate checks (plate + date)
        self.col.create_index([("plate", 1), ("date", 1)])

    def insert_plate(self, plate_text, vehicle_class=None, bbox=None, frame_time=None, extra=None):
        """
        Insert detected plate entry.
        frame_time: python datetime or None => will use now()
        bbox: [x1,y1,x2,y2]
        extra: dict of other info
        """
        if frame_time is None:
            frame_time = datetime.utcnow()
        doc = {
            "plate": plate_text,
            "vehicle_class": vehicle_class,
            "bbox": bbox,
            "date": frame_time,
            "extra": extra or {}
        }
        return self.col.insert_one(doc).inserted_id

    def find_recent(self, plate_text, within_seconds=60):
        """
        Return recent docs with same plate_text within within_seconds.
        Useful to avoid logging duplicates for the same vehicle continuously.
        """
        from datetime import datetime, timedelta
        since = datetime.utcnow() - timedelta(seconds=within_seconds)
        return list(self.col.find({"plate": plate_text, "date": {"$gte": since}}))
