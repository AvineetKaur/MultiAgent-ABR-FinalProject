from src.events.base_event import BaseEvent


class CacheStoreEvent(BaseEvent):
    """
    Event sent by the EdgeServer to the VirtualClient
    requesting that a downloaded video segment be stored
    in the VirtualClient cache.
    """

    def __init__(
        self,
        request_id,
        event_time,
        requester_id,
        receiver_id,
        video_name,
        segment_id,
        segment_quality,
        segment_size_kbits,
        segment_duration_sec,
        file_name,
        download_time_sec=None,
        file_received_time=None,
        is_prefetch=False,
    ):
        super().__init__(
            request_id=request_id,
            event_time=event_time,
            requester_id=requester_id,
            receiver_id=receiver_id,
            event_type="CacheStoreEvent",
        )

        self.video_name = video_name
        self.segment_id = segment_id
        self.segment_quality = segment_quality
        self.segment_size_kbits = segment_size_kbits
        self.segment_duration_sec = segment_duration_sec
        self.file_name = file_name

        # True if this segment was fetched speculatively (prefetch),
        # False if it was fetched for a real, live client request.
        # Used downstream to measure prefetch waste (Quality Control
        # shared-memory metrics).
        self.is_prefetch = is_prefetch

        # Optional download metadata
        self.download_time_sec = download_time_sec
        self.file_received_time = file_received_time
