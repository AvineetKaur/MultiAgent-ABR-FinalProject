class BaseEvent:
    def __init__(self, event_time, event_type,requester_id,receiver_id, request_id=None):
        self.event_time = event_time
        self.event_type = event_type
        self.requester_id = requester_id
        self.receiver_id = receiver_id
        self.request_id = request_id

    def get_event_details(self):
        return {
            "event_time": self.event_time,
            "event_type": self.event_type,
            "requester_id": self.requester_id,
            "receiver_id": self.receiver_id,
            "request_id":self.request_id
        }
    def __lt__(self, other):
        return self.event_time < other.event_time