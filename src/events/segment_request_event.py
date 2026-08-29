from src.events.base_event import BaseEvent


class SegmentRequestEvent(BaseEvent):
    def __init__(
        self,
        event_time,
        requester_id,
        receiver_id,
        video_name,
        segment_id,
        deadline_time,
        request_id,
        segment_quality=None,
        client_buffer_level=0,
        client_id=None,
    ):
        super().__init__(
            event_time=event_time,
            event_type="SEGMENT_REQUEST",
            requester_id=requester_id,
            receiver_id=receiver_id,
        )

        self.request_id = request_id
        self.video_name = video_name
        self.segment_id = segment_id
        self.segment_quality = segment_quality
        self.deadline_time = deadline_time
        self.client_buffer_level = client_buffer_level

        # The real client this segment is ultimately for. On the
        # Client -> EdgeServer hop this equals requester_id already; it
        # matters on the EdgeServer -> RemoteServer hop, where
        # requester_id is the edge server, not the original client, and
        # RemoteServer needs to know which client's network conditions
        # apply (see RemoteServer.register_network_model()).
        self.client_id = client_id


    def get_event_details(self):
        details = super().get_event_details()

        details.update({
            "video_name": self.video_name,
            "segment_id": self.segment_id,
            "segment_quality": self.segment_quality,
            "deadline_time": self.deadline_time,
            "request_id":self.request_id,
            "client_buffer_level": self.client_buffer_level,
            "client_id": self.client_id
        })

        return details