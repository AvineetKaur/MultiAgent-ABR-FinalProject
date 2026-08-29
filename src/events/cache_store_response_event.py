from src.events.base_event import BaseEvent


class CacheStoreResponseEvent(BaseEvent):
    """
    Event sent by the VirtualClient to the EdgeServer
    confirming the result of a cache store operation.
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
        cache_store_success,
        current_cache_size,
        current_cache_entries
    ):

        super().__init__(
            request_id=request_id,
            event_time=event_time,
            requester_id=requester_id,
            receiver_id=receiver_id,
            event_type="CacheStoreResponseEvent"
        )

        self.video_name = video_name
        self.segment_id = segment_id
        self.segment_quality = segment_quality

        # Whether the segment was successfully stored
        self.cache_store_success = cache_store_success

        # Current cache statistics
        self.current_cache_size = current_cache_size
        self.current_cache_entries = current_cache_entries

    