from src.events.base_event import BaseEvent


class SegmentReceivedEvent(BaseEvent):
    def __init__(
        self,
        event_time, requester_id,receiver_id,
        request_id,
        video_name,segment_id,segment_quality,
        segment_size,
        segment_duration,
        download_time,
        request_time,
        deadline_time,
        bandwidth_kbps=None,

    ):
        super().__init__(
            event_time=event_time,
            event_type="SEGMENT_RECEIVED",
            requester_id=requester_id,
            receiver_id=receiver_id
        )

        self.video_name = video_name
        self.segment_id = segment_id
        self.segment_quality = segment_quality
        self.segment_size = segment_size
        self.segment_duration = segment_duration
        self.download_time = download_time
        self.request_time = request_time
        self.deadline_time = deadline_time
        self.request_id = request_id

        # The real bandwidth (kbps) this specific download actually
        # used, as computed live by NetworkModel.calculate_download_time()
        # at the moment of the download -- None for anything that isn't
        # a real network fetch (e.g. this field is simply never set for
        # a cache-hit response, which never goes through RemoteServer).
        self.bandwidth_kbps = bandwidth_kbps

    def get_event_details(self):
        details = super().get_event_details()

        details.update({
            "video_name": self.video_name,
            "segment_id": self.segment_id,
            "segment_quality": self.segment_quality,
            "segment_size": self.segment_size,
            "segment_duration": self.segment_duration,
            "download_time": self.download_time,
            "request_time": self.request_time,
            "deadline_time": self.deadline_time,
            "request_id": self.request_id,
            "bandwidth_kbps": self.bandwidth_kbps,
        })

        return details