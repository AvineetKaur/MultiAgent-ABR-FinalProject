from src.events.base_event import BaseEvent

class ClientSegmentReceivedEvent(BaseEvent):

    def __init__(
        self,
        request_id,
        requester_id,
        receiver_id,
        event_time,
        video_name,
        segment_id,
        segment_quality,
        segment_size,
        segment_duration,
        request_time,
        download_time,
        deadline_time,
        cache_status,
        bandwidth_kbps=None,
    ):

        super().__init__(
            request_id=request_id,
            requester_id=requester_id,
            receiver_id=receiver_id,
            event_time=event_time,
            event_type="ClientSegmentReceivedEvent"
        )

        self.video_name = video_name
        self.segment_id = segment_id
        self.segment_quality = segment_quality
        self.segment_size = segment_size
        self.segment_duration = segment_duration
        self.request_time = request_time
        self.download_time = download_time
        self.deadline_time = deadline_time
        self.cache_status = cache_status

        # The real bandwidth (kbps) this segment's download actually
        # used -- None for a cache hit, since nothing was downloaded.
        # See SegmentReceivedEvent.bandwidth_kbps for where this
        # originates.
        self.bandwidth_kbps = bandwidth_kbps