# test_insert.py
from db import PlateDB

# Initialize connection
db = PlateDB()

# Try inserting a test record
test_id = db.insert_plate(
    plate_text="KA01AB9999",
    vehicle_class="Car",
    bbox=[120, 220, 320, 420],
)

print("✅ Inserted record with ID:", test_id)
