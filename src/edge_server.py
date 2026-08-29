from src.socket_model import Socket
from src.events.segment_request_event import SegmentRequestEvent
from src.events.segment_deadline_check_event import SegmentDeadlineCheckEvent
from src.events.client_segment_received_event import ClientSegmentReceivedEvent
from src.events.connection_established_event import ConnectionEstablishedEvent
from src.events.mpd_request_event import MPDRequestEvent
from src.events.mpd_received_event import MPDReceivedEvent
from src.events.cache_store_event import CacheStoreEvent
from src.constants import BITRATE_TO_QUALITY, QUALITY_TO_BITRATE
class EdgeServer:
    def __init__(self, edge_server_id,ip_address,port):

        self.edge_server_id=edge_server_id
        self.remote_server_id = None

        self.edge_socket=Socket(
            ip_address=ip_address,
            owner_id=edge_server_id,
            port=port
        )

        self.virtual_clients={}
        self.edge_server_logs = []

        self.pending_requests = {}
        self.request_counter= 1

        # request_ids that were abandoned by
        # handle_segment_deadline_check_event() because their real
        # response hadn't arrived by the segment's own deadline. The
        # original, very-late response for one of these request_ids
        # will still eventually arrive (RemoteServer has no way to
        # "unschedule" it) -- this set is how
        # handle_segment_received_event() recognizes that late arrival
        # as an expected, already-handled case instead of raising an
        # error and crashing the run.
        self.abandoned_request_ids = set()

        # Tracks which real client is waiting on an in-flight MPD request,
        # keyed by request_id, so the response can be routed back to the
        # correct client instead of a hardcoded id.
        self.pending_mpd_requests = {}

    def handle_segment_request_event(self, event):
        """
        Handle a SegmentRequestEvent received by the EdgeServer.

        requester_id:
            The component that created the request.
            For a client-to-edge request, this is the real client.

        receiver_id:
            The intended receiver.
            For this handler, it must match this EdgeServer.
        """

        event_time = event.event_time
        requester_id = event.requester_id
        receiver_id = event.receiver_id
        video_name = event.video_name
        segment_id = event.segment_id
        deadline_time = event.deadline_time

        client_buffer_level = getattr(
            event,
            "client_buffer_level",
            0
        )

        # Validate that this event belongs to this EdgeServer.
        if receiver_id != self.edge_server_id:
            raise ValueError(
                f"Request receiver '{receiver_id}' does not match "
                f"EdgeServer '{self.edge_server_id}'."
            )

        # In this flow, the requester is the real client.
        client_id = requester_id

        virtual_client = self.get_virtual_client(
            client_id
        )
        # --------------------------------------------------
        # Startup deadline for first segment
        # --------------------------------------------------

        if segment_id == 1 and client_buffer_level <= 0:
            deadline_time = (
                event_time + virtual_client.segment_duration
            )

        selected_bitrate = virtual_client.decide_quality(
            client_buffer_level, segment_id=segment_id
        )

        if selected_bitrate not in BITRATE_TO_QUALITY:
            raise ValueError(
                f"No quality label is mapped to bitrate "
                f"'{selected_bitrate}'."
            )

        selected_quality = BITRATE_TO_QUALITY[
            selected_bitrate
        ]

        cached_segment = virtual_client.get_cached_segment(
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=selected_quality,
            mark_used=True
        )

        # -----------------------------
        # Cache hit
        # -----------------------------
        if cached_segment is not None:

            self.edge_server_logs.append({
                "action": "CACHE_HIT",
                "event_time": event_time,
                "requester_id": requester_id,
                "receiver_id": receiver_id,
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": selected_quality,
                "selected_bitrate_kbps": selected_bitrate
            })

            client_event = ClientSegmentReceivedEvent(
                request_id=event.request_id,
                event_time=event_time,
                requester_id=self.edge_server_id,
                receiver_id=requester_id,
                video_name=video_name,
                segment_id=segment_id,
                segment_quality=selected_quality,
                segment_size=cached_segment[
                    "segment_size_kbits"
                ],
                segment_duration=cached_segment[
                    "segment_duration_sec"
                ],
                request_time=event_time,
                download_time=0,
                deadline_time=deadline_time,
                cache_status="CACHE_HIT"
            )

            # This segment has now been delivered and will never be
            # asked for again (segments play strictly in order, no
            # replay) -- free its cache slot immediately instead of
            # letting it sit there forever. Without this, cached_segments
            # only ever grows, the "cache full" check inside
            # create_prefetch_requests() below trips almost immediately,
            # and prefetching silently stops for the rest of the session.
            virtual_client.remove_cached_segment(
                video_name=video_name,
                segment_id=segment_id,
                segment_quality=selected_quality
            )

            # Now that this segment is delivered, opportunistically try
            # to fill any free cache capacity with what comes next.
            #
            # client_buffer_level is the buffer level from BEFORE this
            # segment arrived (that's what the client sent along with
            # its request). Add this segment's own duration to
            # approximate the buffer level AFTER it lands -- otherwise
            # every prefetch prediction would be made as if this
            # delivery never happened, which is stale by exactly one
            # segment's worth of buffer.
            post_delivery_buffer_level = (
                client_buffer_level
                + cached_segment["segment_duration_sec"]
            )

            prefetch_events = virtual_client.create_prefetch_requests(
                event_time=event_time,
                current_segment_id=segment_id,
                client_buffer_level=post_delivery_buffer_level
            )

            return [client_event] + prefetch_events

        # -----------------------------
        # Cache miss
        # -----------------------------
        # Reuse the client's own request_id end-to-end instead of minting a
        # new one here. Previously a cache HIT returned the client's
        # original request_id, but a cache MISS returned a fresh integer
        # from self.request_counter -- two different id spaces that made it
        # unreliable to correlate rows when building evaluation metrics.
        request_id = event.request_id

        self.pending_requests[request_id] = {
            "client_id": requester_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": selected_quality,
            "selected_bitrate_kbps": selected_bitrate,
            "is_prefetch": False,
            "client_buffer_level": client_buffer_level
        }

        self.edge_server_logs.append({
            "action": "CACHE_MISS",
            "event_time": event_time,
            "request_id": request_id,
            "requester_id": requester_id,
            "receiver_id": receiver_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": selected_quality,
            "selected_bitrate_kbps": selected_bitrate
        })

        forwarded_request_event = SegmentRequestEvent(
            event_time=event_time,
            requester_id=self.edge_server_id,
            receiver_id=self.remote_server_id,
            request_id=request_id,
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=selected_quality,
            deadline_time=deadline_time,
            client_id=requester_id
        )

        # A self-addressed alarm, scheduled for this request's own
        # deadline_time. See SegmentDeadlineCheckEvent's docstring --
        # this is what lets EdgeServer notice and react to a request
        # that's still outstanding once the client's buffer would have
        # run dry, instead of only ever finding out after the fact.
        # Live requests only -- see handle_prefetch_request_event(),
        # which deliberately does not set one of these up.
        deadline_check_event = SegmentDeadlineCheckEvent(
            event_time=deadline_time,
            requester_id=self.edge_server_id,
            receiver_id=self.edge_server_id,
            request_id=request_id,
            client_id=requester_id,
            video_name=video_name,
            segment_id=segment_id,
        )

        return [forwarded_request_event, deadline_check_event]

    def handle_prefetch_request_event(self, event):
        """
        Handle a PrefetchRequestEvent received from a VirtualClient.

        Unlike handle_segment_request_event(), the sender genuinely is
        the VirtualClient (event.requester_id); event.client_id tells
        us which real client this prefetch is for, so nothing needs to
        be inferred from requester_id.

        This is the one place a prefetch's quality gets decided -- via
        the same select_bitrate() call handle_segment_request_event()
        uses for live requests, so quality selection only ever happens
        once per decision, live or prefetch.
        """

        event_time = event.event_time
        receiver_id = event.receiver_id
        video_name = event.video_name
        segment_id = event.segment_id
        client_id = event.client_id
        client_buffer_level = event.client_buffer_level
        request_id = event.request_id

        if receiver_id != self.edge_server_id:
            raise ValueError(
                f"Prefetch request receiver '{receiver_id}' does not "
                f"match EdgeServer '{self.edge_server_id}'."
            )

        virtual_client = self.get_virtual_client(client_id)

        selected_bitrate = virtual_client.decide_quality(
            client_buffer_level, segment_id=segment_id
        )

        if selected_bitrate not in BITRATE_TO_QUALITY:
            raise ValueError(
                f"No quality label is mapped to bitrate "
                f"'{selected_bitrate}'."
            )

        selected_quality = BITRATE_TO_QUALITY[selected_bitrate]

        cached_segment = virtual_client.get_cached_segment(
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=selected_quality
        )

        # -----------------------------
        # Already cached: nothing to do.
        # -----------------------------
        if cached_segment is not None:

            self.edge_server_logs.append({
                "action": "PREFETCH_ALREADY_CACHED",
                "event_time": event_time,
                "request_id": request_id,
                "client_id": client_id,
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": selected_quality,
                "selected_bitrate_kbps": selected_bitrate
            })

            return None

        # -----------------------------
        # Not cached: fetch it from RemoteServer, same as a live miss.
        # -----------------------------
        self.pending_requests[request_id] = {
            "client_id": client_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": selected_quality,
            "selected_bitrate_kbps": selected_bitrate,
            "is_prefetch": True
        }

        self.edge_server_logs.append({
            "action": "PREFETCH_CACHE_MISS",
            "event_time": event_time,
            "request_id": request_id,
            "client_id": client_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": selected_quality,
            "selected_bitrate_kbps": selected_bitrate
        })

        # A prefetch has no real playback deadline. This synthetic
        # value only exists because SegmentRequestEvent (reused here
        # for the edge -> remote hop, since fetching from the origin is
        # identical work either way) requires one; it isn't used for
        # anything meaningful downstream for a prefetch.
        deadline_time = event_time + client_buffer_level

        return SegmentRequestEvent(
            event_time=event_time,
            requester_id=self.edge_server_id,
            receiver_id=self.remote_server_id,
            request_id=request_id,
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=selected_quality,
            deadline_time=deadline_time,
            client_id=client_id
        )

    def handle_segment_deadline_check_event(self, event):
        """
        Fires at the deadline_time of a live segment request. See
        SegmentDeadlineCheckEvent's docstring for the full reasoning.

        If request_id is no longer in self.pending_requests, the real
        response already arrived on time (handle_cache_store_response_
        event() already deleted it) -- nothing to do.

        Otherwise the request is still outstanding at its own deadline:
        abandon it (remove it from pending_requests, remember its
        request_id in abandoned_request_ids so its eventual very-late
        real response is recognized and discarded rather than crashing
        the run) and immediately issue a fresh request for the same
        segment at the lowest available quality -- mirroring how a real
        player gives up on a stalled request instead of waiting
        indefinitely for it.

        The retry uses a NEW request_id (not the original one) for the
        EdgeServer <-> RemoteServer leg, so the abandoned request's own
        very-late response (which will still eventually arrive) can
        never be confused with the retry's response -- they're two
        distinct in-flight requests as far as RemoteServer is concerned.
        The retry's pending_requests entry remembers the ORIGINAL
        request_id (original_request_id) so that once the retry
        completes, handle_cache_store_response_event() can hand the
        real Client back a response tagged with the request_id it
        actually asked with -- the real Client never needs to know an
        abandonment happened internally.

        Only ever called for live requests -- see
        handle_segment_request_event(), which is the only place that
        schedules one of these. Prefetches deliberately never get one.
        """

        request_id = event.request_id

        if request_id not in self.pending_requests:
            # Real response already arrived on time. Nothing to do.
            return None

        abandoned_request = self.pending_requests.pop(request_id)
        self.abandoned_request_ids.add(request_id)

        self.edge_server_logs.append({
            "action": "SEGMENT_REQUEST_ABANDONED",
            "event_time": event.event_time,
            "request_id": request_id,
            "client_id": event.client_id,
            "video_name": event.video_name,
            "segment_id": event.segment_id,
            "originally_requested_quality":
                abandoned_request.get("segment_quality"),
            "originally_requested_bitrate_kbps":
                abandoned_request.get("selected_bitrate_kbps"),
        })

        virtual_client = self.get_virtual_client(event.client_id)

        lowest_bitrate = min(virtual_client.available_qualities)
        lowest_quality = BITRATE_TO_QUALITY[lowest_bitrate]

        retry_request_id = (
            f"{event.client_id}_RETRY_{self.request_counter:05d}"
        )
        self.request_counter += 1

        # The original request's own deadline_time was defined as
        # "buffer runs dry at this moment" -- so buffer is
        # approximately zero right now, at the point of abandonment.
        # There's no live buffer reading available to EdgeServer here
        # more precise than that, so the retry's own deadline uses the
        # same convention already used elsewhere in this file for a
        # zero-buffer moment (see the segment_id == 1 startup case
        # above): one segment's worth of playback time from now.
        retry_deadline_time = (
            event.event_time + virtual_client.segment_duration
        )

        self.pending_requests[retry_request_id] = {
            "client_id": event.client_id,
            "video_name": event.video_name,
            "segment_id": event.segment_id,
            "segment_quality": lowest_quality,
            "selected_bitrate_kbps": lowest_bitrate,
            "is_prefetch": False,
            "client_buffer_level": 0,
            "is_retry_after_abandonment": True,
            "original_request_id": request_id,
        }

        self.edge_server_logs.append({
            "action": "SEGMENT_RETRY_AFTER_ABANDONMENT",
            "event_time": event.event_time,
            "request_id": retry_request_id,
            "original_request_id": request_id,
            "client_id": event.client_id,
            "video_name": event.video_name,
            "segment_id": event.segment_id,
            "segment_quality": lowest_quality,
            "selected_bitrate_kbps": lowest_bitrate,
        })

        # Deliberately no second SegmentDeadlineCheckEvent for the
        # retry: it's already at the lowest available quality, so
        # there's nowhere further to downgrade to. If the retry itself
        # also can't complete quickly (e.g. bandwidth is still
        # catastrophically low), it simply waits for real recovery --
        # the same behavior as before this fix, just now only reachable
        # after already having tried the cheapest option.
        return SegmentRequestEvent(
            event_time=event.event_time,
            requester_id=self.edge_server_id,
            receiver_id=self.remote_server_id,
            request_id=retry_request_id,
            video_name=event.video_name,
            segment_id=event.segment_id,
            segment_quality=lowest_quality,
            deadline_time=retry_deadline_time,
            client_id=event.client_id,
        )

    def handle_segment_received_event(self, received_event):
        """
        Handle a segment returned by the RemoteServer.

        Flow:
        1. Validate the sender and receiver.
        2. Find and validate the original pending request.
        3. Save the received-segment information in pending_requests.
        4. Create a CacheStoreEvent for the associated VirtualClient.
        5. Keep the pending request until cache storage is confirmed.
        """

        # --------------------------------------------------
        # Extract event information
        # --------------------------------------------------

        requester_id = received_event.requester_id
        receiver_id = received_event.receiver_id
        event_time = received_event.event_time
        request_id = received_event.request_id

        video_name = received_event.video_name
        segment_id = received_event.segment_id
        segment_quality = received_event.segment_quality
        segment_size = received_event.segment_size
        segment_duration = received_event.segment_duration
        download_time = received_event.download_time
        request_time = received_event.request_time
        deadline_time = received_event.deadline_time
        bandwidth_kbps = getattr(received_event, "bandwidth_kbps", None)

        # --------------------------------------------------
        # Validate sender
        # --------------------------------------------------

        if requester_id != self.remote_server_id:
            raise ValueError(
                f"Segment sender '{requester_id}' does not match "
                f"RemoteServer '{self.remote_server_id}'."
            )

        # --------------------------------------------------
        # Validate receiver
        # --------------------------------------------------

        if receiver_id != self.edge_server_id:
            raise ValueError(
                f"Segment receiver '{receiver_id}' does not match "
                f"EdgeServer '{self.edge_server_id}'."
            )

        # --------------------------------------------------
        # Confirm request is pending
        # --------------------------------------------------

        if request_id not in self.pending_requests:
            if request_id in self.abandoned_request_ids:
                # This is the original, very-late response for a
                # request that handle_segment_deadline_check_event()
                # already gave up on and replaced -- expected, not an
                # error. The client already got (or will get) a real
                # segment from the retry instead; this stale one is
                # simply discarded.
                self.edge_server_logs.append({
                    "action": "LATE_RESPONSE_FOR_ABANDONED_REQUEST_DISCARDED",
                    "event_time": event_time,
                    "request_id": request_id,
                    "video_name": video_name,
                    "segment_id": segment_id,
                })
                return None

            raise ValueError(
                f"No pending request found for request_id '{request_id}'."
            )

        request = self.pending_requests[request_id]
        client_id = request["client_id"]

        # --------------------------------------------------
        # Validate returned segment
        # --------------------------------------------------

        if video_name != request["video_name"]:
            raise ValueError(
                f"Returned video '{video_name}' does not match "
                f"requested video '{request['video_name']}'."
            )

        if segment_id != request["segment_id"]:
            raise ValueError(
                f"Returned segment '{segment_id}' does not match "
                f"requested segment '{request['segment_id']}'."
            )

        if segment_quality != request["segment_quality"]:
            raise ValueError(
                f"Returned quality '{segment_quality}' does not match "
                f"requested quality '{request['segment_quality']}'."
            )

        # --------------------------------------------------
        # Find associated VirtualClient
        # --------------------------------------------------

        virtual_client = self.get_virtual_client(client_id)
        virtual_client_id = virtual_client.virtual_client_id

        # Adjust this attribute name if your VirtualClient uses another ID field.
        virtual_client_id = virtual_client.virtual_client_id
        # --------------------------------------------------
        # Update VirtualClient bandwidth history
        # --------------------------------------------------

        if download_time is not None and download_time > 0:
            measured_throughput_kbps = (
                virtual_client.update_bandwidth_history(
                    segment_size_kbits=segment_size,
                    download_time_sec=download_time,
                )
            )
        else:
            measured_throughput_kbps = None
        # --------------------------------------------------
        # Check deadline
        # --------------------------------------------------

        deadline_missed = (
            event_time > deadline_time
            if deadline_time is not None
            else False
        )

        # --------------------------------------------------
        # Save information for the next event
        # --------------------------------------------------
        # CacheStoreResponseEvent will use this information
        # to create ClientSegmentReceivedEvent.

        request.update({
            "event_time": event_time,
            "request_time": request_time,
            "deadline_time": deadline_time,
            "deadline_missed": deadline_missed,
            "segment_quality": segment_quality,
            "segment_size": segment_size,
            "segment_duration": segment_duration,
            "download_time": download_time,
            "virtual_client_id": virtual_client_id,
            "bandwidth_kbps": bandwidth_kbps,
        })

        # --------------------------------------------------
        # Log segment reception
        # --------------------------------------------------

        self.edge_server_logs.append({
            "action": "SEGMENT_RECEIVED_FROM_REMOTE_SERVER",
            "request_id": request_id,
            "event_time": event_time,
            "requester_id": requester_id,
            "receiver_id": receiver_id,
            "client_id": client_id,
            "virtual_client_id": virtual_client_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality,
            "segment_size_kbits": segment_size,
            "segment_duration_sec": segment_duration,
            "download_time_sec": download_time,
            "request_time": request_time,
            "deadline_time": deadline_time,
            "deadline_missed": deadline_missed,
            "next_event": "CacheStoreEvent",
            "measured_throughput_kbps": measured_throughput_kbps,
            "bandwidth_kbps": bandwidth_kbps,
        })

        # --------------------------------------------------
        # Ask VirtualClient to store the segment
        # --------------------------------------------------

        return CacheStoreEvent(
            event_time=event_time,
            requester_id=self.edge_server_id,
            receiver_id=virtual_client_id,
            request_id=request_id,
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=segment_quality,
            segment_size_kbits=segment_size,
            segment_duration_sec=segment_duration,

            # Use the actual filename from SegmentReceivedEvent
            # if your event already contains it.
            file_name=getattr(received_event, "file_name", None),

            download_time_sec=download_time,
            file_received_time=event_time,
            is_prefetch=request.get("is_prefetch", False),
        )
    
                
    
    def register_virtual_client(self, virtual_client):
        """
        Register a VirtualClient for a real client.
        """
        self.virtual_clients[virtual_client.client_id] = virtual_client


    def get_virtual_client(self, client_id):

        """
        Return the VirtualClient associated with a real client.
        """
        if client_id not in self.virtual_clients:
            raise ValueError(
                f"No VirtualClient registered for client '{client_id}'."
            )

        return self.virtual_clients[client_id]
    
    def handle_connection_request_event(self, event):
        """
        Process a connection request from a real client and return
        a ConnectionAcceptedEvent addressed back to that client.
        """

        client_id = event.requester_id

        self.edge_server_logs.append({
            "action": "CONNECTION_REQUEST_RECEIVED",
            "event_time": event.event_time,
            "client_id": client_id,
            "edge_server_id": self.edge_server_id
        })
        print(
            f"[EDGE SERVER] Connection request received "
            f"from {client_id}"
        )

        connection_accepted_event = ConnectionEstablishedEvent(
            event_time=event.event_time,
            requester_id=self.edge_server_id,
            receiver_id=client_id
        )

        self.edge_server_logs.append({
            "action": "CONNECTION_ACCEPTED",
            "event_time": event.event_time,
            "client_id": client_id,
            "edge_server_id": self.edge_server_id
        })

        return connection_accepted_event
    
    def handle_mpd_request_event(self, event):
        """
        Forward the MPD request to the Remote Server.
        """

        # Remember which real client is waiting for this MPD request so
        # the eventual response can be routed back to them, instead of
        # being sent to a hardcoded client id. Keyed by request_id (not
        # video_name) so two clients requesting the same video at
        # overlapping times don't overwrite each other's entry.
        self.pending_mpd_requests[event.request_id] = event.requester_id

        print(
            f"[EDGE SERVER] Forwarding MPD request for "
            f"{event.video_name} to {self.remote_server_id}"
        )

        forwarded_event = MPDRequestEvent(
            event_time=event.event_time,
            requester_id=self.edge_server_id,
            receiver_id=self.remote_server_id,
            video_name=event.video_name,
            request_id=event.request_id
        )

        return forwarded_event

    def handle_mpd_received_event(self, event):

        print(
            f"[EDGE SERVER] MPD received from {event.requester_id}"
        )

        # Look up which real client asked for this MPD, by request_id.
        # Fall back to "client_1" only if nothing was recorded, so
        # behaviour is unchanged for any caller that never went through
        # handle_mpd_request_event() first.
        original_client_id = self.pending_mpd_requests.pop(
            event.request_id,
            "client_1"
        )

        # Mirror the MPD metadata onto the VirtualClient that represents
        # this client at the edge. VirtualClient.select_bitrate() reasons
        # in numeric bitrates (kbps), while the MPD reports quality-tier
        # labels (e.g. "QualityRate1") taken straight from the dataset's
        # CSV column names. Translate labels to numbers here, at the
        # boundary, so VirtualClient's internal contract stays consistent.
        virtual_client = self.virtual_clients.get(original_client_id)

        if virtual_client is not None:
            virtual_client.video_name = event.video_name
            virtual_client.available_qualities = sorted(
                QUALITY_TO_BITRATE[quality_label]
                for quality_label in event.available_qualities
            )
            virtual_client.segment_duration = event.segment_duration
            virtual_client.total_segments = event.total_segments

        return MPDReceivedEvent(
            event_time=event.event_time,
            requester_id=self.edge_server_id,
            receiver_id=original_client_id,
            video_name=event.video_name,
            available_qualities=event.available_qualities,
            segment_duration=event.segment_duration,
            total_segments=event.total_segments,
            request_id=event.request_id
        )
    def handle_cache_store_response_event(self, response_event):
        """
        Handle a CacheStoreResponseEvent received from the VirtualClient.

        Flow:
        1. Validate sender and receiver.
        2. Verify cache storage succeeded.
        3. Retrieve the original pending request.
        4. Create ClientSegmentReceivedEvent.
        5. Remove completed request.
        """

        # --------------------------------------------------
        # Extract event information
        # --------------------------------------------------

        requester_id = response_event.requester_id
        receiver_id = response_event.receiver_id

        request_id = response_event.request_id
        event_time = response_event.event_time

        video_name = response_event.video_name
        segment_id = response_event.segment_id
        segment_quality = response_event.segment_quality

        # --------------------------------------------------
        # Validate sender
        # --------------------------------------------------

        

        # --------------------------------------------------
        # Validate receiver
        # --------------------------------------------------

        if receiver_id != self.edge_server_id:
            raise ValueError(
                f"CacheStoreResponse receiver '{receiver_id}' does not "
                f"match EdgeServer '{self.edge_server_id}'."
            )

        # --------------------------------------------------
        # Validate cache storage
        # --------------------------------------------------

        if not response_event.cache_store_success:
            raise RuntimeError(
                "VirtualClient failed to cache the segment."
            )

        # --------------------------------------------------
        # Confirm pending request exists
        # --------------------------------------------------

        if request_id not in self.pending_requests:
            raise ValueError(
                f"No pending request found for '{request_id}'."
            )

        request = self.pending_requests[request_id]
        expected_virtual_client = request["virtual_client_id"]
        if requester_id != expected_virtual_client:

            raise ValueError(

                f"Expected CacheStoreResponse from "

                f"'{expected_virtual_client}', "

                f"received '{requester_id}'."
    )

        is_prefetch = request.get("is_prefetch", False)

        # --------------------------------------------------
        # Prefetch: segment is now cached. Nothing to deliver --
        # nobody asked for it yet, so finish silently.
        # --------------------------------------------------

        if is_prefetch:

            self.edge_server_logs.append({
                "action": "PREFETCH_COMPLETED",
                "request_id": request_id,
                "client_id": request["client_id"],
                "video_name": video_name,
                "segment_id": segment_id,
                "segment_quality": segment_quality,
                "cache_entries": response_event.current_cache_entries,
                "cache_size_kbits": response_event.current_cache_size
            })

            del self.pending_requests[request_id]

            return None

        # --------------------------------------------------
        # Live: create final event for Client
        # --------------------------------------------------

        client_event = ClientSegmentReceivedEvent(

            event_time=event_time,

            requester_id=self.edge_server_id,

            receiver_id=request["client_id"],

            # If this request was actually a retry issued by
            # handle_segment_deadline_check_event() after abandoning the
            # original, hand the real Client back a response tagged
            # with the ORIGINAL request_id it actually asked with --
            # that's the id its own SEGMENT_REQUEST_CREATED log entry
            # used, and what build_segment_results() later pairs
            # against. The Client never needs to know an internal
            # abandonment-and-retry happened.
            request_id=request.get("original_request_id", request_id),

            video_name=video_name,

            segment_id=segment_id,

            segment_quality=segment_quality,

            segment_size=request["segment_size"],

            segment_duration=request["segment_duration"],

            request_time=request["request_time"],

            download_time=request["download_time"],

            deadline_time=request["deadline_time"],

            cache_status="CACHE_MISS",

            bandwidth_kbps=request.get("bandwidth_kbps"),
        )

        # --------------------------------------------------
        # Log successful completion
        # --------------------------------------------------

        self.edge_server_logs.append({

            "action": "REQUEST_COMPLETED",

            "request_id": request_id,

            "client_id": request["client_id"],

            "video_name": video_name,

            "segment_id": segment_id,

            "segment_quality": segment_quality,

            "cache_entries": response_event.current_cache_entries,

            "cache_size_kbits": response_event.current_cache_size,

            "deadline_missed": request["deadline_missed"]
        })

        # --------------------------------------------------
        # Remove completed request
        # --------------------------------------------------

        del self.pending_requests[request_id]

        # --------------------------------------------------
        # Now that this segment is delivered, opportunistically try to
        # fill any free cache capacity with what comes next.
        # --------------------------------------------------

        virtual_client = self.get_virtual_client(request["client_id"])

        # This segment has now been delivered and will never be asked
        # for again (segments play strictly in order, no replay) -- free
        # its cache slot immediately. Same reasoning as the cache-hit
        # branch in handle_segment_request_event(); see the comment
        # there for the full explanation of why this matters.
        virtual_client.remove_cached_segment(
            video_name=video_name,
            segment_id=segment_id,
            segment_quality=segment_quality
        )

        # Same correction as the cache-hit branch: request["client_buffer_level"]
        # is from BEFORE this segment arrived. Add its duration to
        # approximate the buffer level AFTER delivery.
        post_delivery_buffer_level = (
            request["client_buffer_level"]
            + request["segment_duration"]
        )

        prefetch_events = virtual_client.create_prefetch_requests(
            event_time=event_time,
            current_segment_id=segment_id,
            client_buffer_level=post_delivery_buffer_level
        )

        return [client_event] + prefetch_events