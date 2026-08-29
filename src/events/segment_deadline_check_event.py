from src.events.base_event import BaseEvent


class SegmentDeadlineCheckEvent(BaseEvent):
    """
    A self-check alarm EdgeServer sets for itself the moment it forwards
    a live segment request to RemoteServer, scheduled for exactly that
    request's own deadline_time (when the client's buffer would run
    dry).

    If the real response has already arrived by the time this fires,
    EdgeServer.handle_segment_deadline_check_event() finds the
    request_id no longer in self.pending_requests and does nothing --
    the request succeeded on time, there's nothing to check.

    If the response is still outstanding, the request is treated as
    abandoned: removed from pending_requests (so its eventual, possibly
    very late, real response is recognized and discarded instead of
    crashing the run) and immediately replaced with a fresh request for
    the same segment at the lowest available quality. This mirrors how
    a real player behaves -- it never waits indefinitely for one chunk,
    it gives up and asks for something smaller instead.

    Deliberately only fires for live segment requests, not prefetches --
    a prefetch isn't blocking playback, so abandoning and retrying it
    during a network crisis would just spend more effort on a
    speculative fetch, not fix anything real.
    """

    def __init__(
        self,
        event_time,
        requester_id,
        receiver_id,
        request_id,
        client_id,
        video_name,
        segment_id,
    ):
        super().__init__(
            event_time=event_time,
            event_type="SEGMENT_DEADLINE_CHECK",
            requester_id=requester_id,
            receiver_id=receiver_id,
        )

        self.request_id = request_id
        self.client_id = client_id
        self.video_name = video_name
        self.segment_id = segment_id

    def get_event_details(self):
        details = super().get_event_details()

        details.update({
            "client_id": self.client_id,
            "video_name": self.video_name,
            "segment_id": self.segment_id,
        })

        return details
