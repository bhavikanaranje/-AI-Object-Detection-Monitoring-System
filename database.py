import sqlite3
from datetime import datetime

DB_NAME = "detections.db"


# Connect to database
def get_connection():
    return sqlite3.connect(DB_NAME)


# Create all required tables
def create_database():

    conn = get_connection()
    cursor = conn.cursor()

    # Existing image detection history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            object_name TEXT,
            confidence REAL,
            detection_time TEXT
        )
    """)

    # New monitoring events table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS monitoring_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT,
            object_id TEXT,
            object_name TEXT,
            details TEXT,
            event_time TEXT
        )
    """)

    conn.commit()
    conn.close()


# Save image detection
def save_detection(image_name, object_name, confidence):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detections
        (image_name, object_name, confidence, detection_time)
        VALUES (?, ?, ?, ?)
    """, (
        image_name,
        object_name,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# Retrieve image detection history
def get_all_detections():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM detections
        ORDER BY id DESC
    """)

    data = cursor.fetchall()
    conn.close()

    return data


# Clear image detection history
def clear_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM detections")

    conn.commit()
    conn.close()


# Save monitoring event
def save_monitoring_event(
    event_type,
    object_id="",
    object_name="person",
    details=""
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO monitoring_events
        (event_type, object_id, object_name, details, event_time)
        VALUES (?, ?, ?, ?, ?)
    """, (
        event_type,
        str(object_id),
        object_name,
        details,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# Retrieve monitoring events
def get_monitoring_events():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM monitoring_events
        ORDER BY id DESC
    """)

    data = cursor.fetchall()
    conn.close()

    return data


# Clear monitoring events
def clear_monitoring_events():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM monitoring_events")

    conn.commit()
    conn.close()


# Initialize database
create_database()