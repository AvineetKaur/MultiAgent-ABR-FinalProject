from src.events.base_event import BaseEvent


class MPDRequestEvent(BaseEvent):
    def __init__(
        self,
        event_time,
        requester_id,
        receiver_id,
        video_name,
        request_id=None
    ):
        super().__init__(
            event_time=event_time,
            event_type="MPD_REQUEST",
            requester_id=requester_id,
            receiver_id=receiver_id,
            request_id=request_id
        )

        self.video_name = video_name