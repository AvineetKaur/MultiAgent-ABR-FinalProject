from src.events.base_event import BaseEvent
class ConnectionRequestEvent(BaseEvent):

    def __init__(
        self,
        event_time,
        requester_id,
        receiver_id,
    ):

        super().__init__(
            event_time=event_time,
            event_type="CONNECTION_REQUEST",
            requester_id=requester_id,
            receiver_id=receiver_id
        )