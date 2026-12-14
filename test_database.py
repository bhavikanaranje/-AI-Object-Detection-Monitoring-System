from database import get_monitoring_events

events = get_monitoring_events()

for event in events:
    print(event)