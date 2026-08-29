from src.events.base_event import BaseEvent


class PrefetchRequestEvent(BaseEvent):
    """
    Event sent by a VirtualClient to its EdgeServer, asking it to
    proactively fetch and cache a future segment before the real client
    has asked for it.

    Unlike SegmentRequestEvent, this is genuinely sent by the
    VirtualClient (requester_id is the virtual client's own id) rather
    than borrowing the real client's identity. client_id is carried
    separately and explicitly, so EdgeServer always knows which real
    client this prefetch is ultimately for, without needing to infer it
    from requester_id.

    There is no deadline_time here on purpose: deadline pressure is a
    live-playback concept. A background prefetch has no real deadline,
    so this class doesn't fabricate one.
    """

    def __init__(
        self,
        event_time,
        requester_id,
        receiver_id,
        request_id,
        video_name,
        segment_id,
        client_id,
        client_buffer_level
    ):
        super().__init__(
            event_time=event_time,
            event_type="PREFETCH_REQUEST",
            requester_id=requester_id,
            receiver_id=receiver_id,
            request_id=request_id
        )

        self.video_name = video_name
        self.segment_id = segment_id
        self.client_id = client_id
        self.client_buffer_level = client_buffer_level

    def get_event_details(self):
        details = super().get_event_details()

        details.update({
            "video_name": self.video_name,
            "segment_id": self.segment_id,
            "client_id": self.client_id,
            "client_buffer_level": self.client_buffer_level
        })

        return details
