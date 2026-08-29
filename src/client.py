from src.events.segment_request_event import SegmentRequestEvent
from src.events.connection_request_event import ConnectionRequestEvent
from src.socket_model import Socket
from src.events.mpd_request_event import MPDRequestEvent

class Client:
    def __init__(self, client_id,ip_address,port):
        self.client_id=client_id
    

        self.client_socket=Socket(
            owner_id=client_id,
            ip_address=ip_address,
            port=port
        )
        self.connected = False
        self.connected_edge_server_id = None
        self.request_counter = 1

        # Stall and rebuffer tracking
        self.stall_count = 0
        self.is_stalling = False
        self.current_stall_start_time_sec = None
        self.stall_durations_sec = []
        self.total_rebuffer_time_sec = 0

        #connection variables
        self.connected_to_server=False

        
        # Playback state
        self.playback_position_sec = 0
        self.playback_started=False

        # Bandwidth estimation state
        self.last_measured_bandwidth_kbps = None


        # Client logs
        self.logs = []

        self.video_name = None

        # buffer values
        self.max_buffer = 20
        self.buffer_level=0
        self.buffer_threshold=4
        self.buffered_segments = []

        # When True, the Client drives itself through the full pipeline:
        # MPD request on connection, then one segment request after
        # another until total_segments is reached. Off by default so
        # every existing caller (simulation_runner.py, current tests)
        # behaves exactly as before.
        self.autonomous_mode = False

    #Check if playback can be started or not
    def can_start_playback(self):
        return (
            not self.playback_started
            and self.buffer_level >= self.buffer_threshold
        )
    
    #start playback
    def start_playback(self, current_time):
      
        
        if not self.can_start_playback():
           return False
        self.playback_started=True
        self.logs.append({
            "action": "PLAYBACK_STARTED",
            "event_time": current_time,
            "buffer_level_sec": self.buffer_level,
            "buffer_threshold_sec": self.buffer_threshold,
            "playback_position_sec": self.playback_position_sec
        })   
        return True
            
    # Tiny tolerance to absorb floating-point drift from repeated
    # buffer_level additions (e.g. 16.000000000000004 instead of
    # exactly 16.0) -- without this, a segment that should exactly
    # fill the buffer can be falsely rejected as an overflow.
    BUFFER_EPSILON = 1e-6

    def add_to_playback_buffer(self,event_time,segment_id,segment_duration):
        if self.buffer_level + segment_duration > self.max_buffer + self.BUFFER_EPSILON:
            raise ValueError(
                f"Cannot add segment {segment_id}. "
                f"Current buffer={self.buffer_level}s, "
                f"segment duration is {segment_duration} sec, "
                f"max buffer is {self.max_buffer} sec."
            )
        self.buffered_segments.append({
        "segment_id": segment_id,
        "remaining_duration_sec": segment_duration
        })
        self.buffer_level += segment_duration
        self.logs.append({
            "action": "SEGMENT_ADDED_TO_BUFFER",
            "event_time":event_time,
            "segment_id": segment_id,
            "segment_duration_sec": segment_duration,
            "buffer_level_sec": self.buffer_level,
            "max_buffer_sec": self.max_buffer,
            "buffered_segments":len(self.buffered_segments)
        })

    def next_available_request_time(self, current_time):
        """
        A real player stops pre-buffering once its buffer is full and
        resumes once playback has drained enough room. Rather than
        requesting the next segment at the current time (which can
        overflow max_buffer when downloads outpace playback), compute
        the earliest future time at which there will be room for one
        more segment -- assuming the buffer drains at its normal
        1-real-second-per-1-buffer-second rate from here on.

        If there's already room, returns current_time unchanged --
        identical to the previous immediate-request behavior.
        """
        projected_buffer_level = self.buffer_level + self.segment_duration
        overflow = projected_buffer_level - self.max_buffer

        if overflow <= 0:
            return current_time

        return current_time + overflow

    #create segment request for server
    def create_segment_request_event (self,event_time,server_id,segment_id):
        
        request_id = f"{self.client_id}_REQ_{self.request_counter:05d}"
        self.request_counter += 1

        deadline_time = event_time + self.buffer_level

        request_event=SegmentRequestEvent(
            event_time=event_time,
            request_id=request_id,
            requester_id=self.client_id,
            receiver_id=self.connected_edge_server_id,
            video_name=self.video_name,
            segment_id=segment_id,
            deadline_time=deadline_time,
            client_buffer_level=self.buffer_level,
            client_id=self.client_id
        )
        self.logs.append({
            "action": "SEGMENT_REQUEST_CREATED",
            "event_time": event_time,
            "request_id": request_id,
            "receiver_id": self.connected_edge_server_id,
            "requester_id": self.client_id,
            "video_name": self.video_name,
            "segment_id": segment_id,
            "deadline_time": deadline_time,
            "buffer_before_request_sec":self.buffer_level,
            "playback_position_before_request_sec":self.playback_position_sec,
            "stall_count_before_request":self.stall_count,
            "rebuffer_time_before_request_sec":self.total_rebuffer_time_sec,
            "is_stalling_before_request":self.is_stalling
        })
        return request_event
    
    #handle segment received from server
    def handle_segment_received_event(self, segment_event):
            # --------------------------------------------------
        # Validate the event receiver
        # --------------------------------------------------

        if segment_event.receiver_id != self.client_id:
            raise ValueError(
                f"Segment receiver '{segment_event.receiver_id}' does not match "
                f"Client '{self.client_id}'."
            )
        
       
        self.add_to_playback_buffer(event_time=segment_event.event_time,segment_id=segment_event.segment_id,
                           segment_duration=segment_event.segment_duration)
        
        if self.is_stalling:
            self.end_stall(
                current_time_sec=
                    segment_event.event_time
            )
            
        self.start_playback(segment_event.event_time)
        self.logs.append({
            "action": "SEGMENT_RECEIVED_HANDLED",
            "event_time":segment_event.event_time,
            "request_id": getattr(segment_event, "request_id", None),
            "segment_id": segment_event.segment_id,
            "bitrate_kbps": segment_event.segment_quality,
            "file_size_kbits": segment_event.segment_size,
            "segment_duration_sec": segment_event.segment_duration,
            "download_time_sec": segment_event.download_time,
            "bandwidth_kbps": getattr(segment_event, "bandwidth_kbps", None),
            "cache_status": getattr(segment_event, "cache_status", None),
            "deadline_time": getattr(segment_event, "deadline_time", None),
            "buffer_after_download_sec":self.buffer_level,
            "playback_position_after_download_sec":self.playback_position_sec,
            "stall_count_after_download":self.stall_count,
            "rebuffer_time_after_download_sec":self.total_rebuffer_time_sec,
            "is_stalling_after_download":self.is_stalling,
            "playback_started":self.playback_started
    })

        # --------------------------------------------------
        # Autonomous mode: request the next segment, if any.
        # --------------------------------------------------
        if self.autonomous_mode:
            self.next_segment_id = getattr(self, "next_segment_id", 1) + 1

            if self.next_segment_id <= getattr(self, "total_segments", 0):
                next_request_time = self.next_available_request_time(
                    segment_event.event_time
                )
                return self.create_segment_request_event(
                    event_time=next_request_time,
                    server_id=self.connected_edge_server_id,
                    segment_id=self.next_segment_id
                )

        return None

    #connection request to server
    def create_connection_request_event(self, event_time, edge_server_id):
        connection_event=ConnectionRequestEvent(
          event_time=event_time,
          requester_id=self.client_id,
          receiver_id=edge_server_id
      )
        self.logs.append({
            "action": "CONNECTION_REQUEST_CREATED",
            "event_time": event_time,
            "requester_id": self.client_id,
            "receiver_id": edge_server_id
        })
        return connection_event
    
    #handle connection acccepted
    def handle_connection_established_event(self, event):
        self.connected_to_server = True
        self.connected_edge_server_id = event.requester_id

        self.logs.append({
            "action": "CONNECTION_ESTABLISHED",
            "event_time": event.event_time,
            "requester_id": self.client_id,
            "receiver_id": event.receiver_id
        })

        # Autonomous mode: immediately ask for the MPD of whichever video
        # was set on this client beforehand (e.g. by the runner script).
        if self.autonomous_mode and self.video_name:
            return self.create_mpd_request_event(
                event_time=event.event_time,
                video_name=self.video_name
            )

    #create mpd request to server
    def create_mpd_request_event(self, event_time, video_name):
        if not self.connected_to_server:
            raise Exception("Client is not connected to server.")

        self.video_name = video_name

        # Client-id-prefixed, using the same counter as segment requests,
        # so MPD requests are just as globally unique across clients.
        request_id = f"{self.client_id}_MPD_{self.request_counter:05d}"
        self.request_counter += 1

        event = MPDRequestEvent(
            event_time=event_time,
            requester_id=self.client_id,
            receiver_id=self.connected_edge_server_id,
            video_name=video_name,
            request_id=request_id
        )


        self.logs.append({
            "action": "MPD_REQUEST_CREATED",
            "event_time": event_time,
            "request_id": request_id,
            "client_id": self.client_id,
            "receiver_id":  self.connected_edge_server_id,
            "video_name": video_name
        })

        return event
    
    #handle mpd response from server
    def handle_mpd_received_event(self, event):
        self.video_name = event.video_name
        self.available_qualities  = sorted(event.available_qualities)
        self.segment_duration = event.segment_duration
        self.total_segments = event.total_segments
        self.next_segment_id = 1

        self.logs.append({
            "action": "MPD_RESPONSE_RECEIVED",
            "event_time": event.event_time,
            "client_id": self.client_id,
            "video_name": self.video_name,
            "available_qualities": self.available_qualities,
            "segment_duration": self.segment_duration,
            "total_segments": self.total_segments,
            "next_segment_id": 1
        })

        # Autonomous mode: kick off the segment loop with segment 1.
        if self.autonomous_mode and self.total_segments > 0:
            return self.create_segment_request_event(
                event_time=event.event_time,
                server_id=self.connected_edge_server_id,
                segment_id=self.next_segment_id
            )

        return None

    def consume_video(self, playback_time, current_time_sec=None):

        if playback_time < 0:
            raise ValueError("Playback time cannot be negative.")

        if playback_time == 0:
            return 0

        # Waiting for the startup buffer is startup delay,
        # not rebuffering.
        if not self.playback_started:
            return 0

        remaining_playback_time = playback_time

        while remaining_playback_time > 0:

            if not self.buffered_segments:
                self.buffer_level = 0

                # An empty buffer is only a stall while there is still
                # video left to play. After the final segment has been
                # consumed, a playback-state event can cover a little
                # more wall-clock time than the content remaining. That
                # excess time means "the video is finished", not "the
                # viewer is waiting for another segment". Previously we
                # started a zero-duration terminal stall here, making the
                # session summary report one more stall than any segment
                # row recorded.
                total_video_duration = (
                    getattr(self, "total_segments", 0)
                    * getattr(self, "segment_duration", 0)
                )

                if (
                    total_video_duration > 0
                    and self.playback_position_sec
                    >= total_video_duration - self.BUFFER_EPSILON
                ):
                    self.playback_position_sec = total_video_duration
                    self.logs.append({
                        "action": "PLAYBACK_COMPLETED",
                        "event_time": current_time_sec,
                        "client_id": self.client_id,
                        "video_name": self.video_name,
                        "playback_position_sec": self.playback_position_sec,
                        "total_video_duration_sec": total_video_duration,
                    })
                    return 0

                if current_time_sec is not None:
                    stall_start_time = (
                        current_time_sec
                        - remaining_playback_time
                    )
                else:
                    stall_start_time = (
                        self.playback_position_sec
                    )

                self.start_stall(
                    current_time_sec=stall_start_time
                )

                self.logs.append({
                    "action": "PLAYBACK_CONSUMPTION_STOPPED",
                    "event_time": current_time_sec,
                    "unconsumed_playback_time_sec":
                        remaining_playback_time,
                    "buffer_level_sec": self.buffer_level,
                    "playback_position_sec":
                        self.playback_position_sec
                })

                return remaining_playback_time

            current_segment = self.buffered_segments[0]

            available_segment_time = (
                current_segment["remaining_duration_sec"]
            )

            consumed_time = min(
                available_segment_time,
                remaining_playback_time
            )

            current_segment["remaining_duration_sec"] -= (
                consumed_time
            )

            self.buffer_level -= consumed_time
            self.playback_position_sec += consumed_time
            remaining_playback_time -= consumed_time

            if (
                current_segment["remaining_duration_sec"]
                <= 0
            ):
                self.buffered_segments.pop(0)

        self.buffer_level = max(0, self.buffer_level)

        self.logs.append({
            "action": "VIDEO_CONSUMED",
            "event_time": current_time_sec,
            "requested_playback_time_sec": playback_time,
            "consumed_playback_time_sec": playback_time,
            "buffer_level_sec": self.buffer_level,
            "playback_position_sec":
                self.playback_position_sec,
            "buffered_segment_count":
                len(self.buffered_segments)
        })

        return 0
    
    def start_stall(self, current_time_sec):
        if not self.playback_started:
            return

        if self.is_stalling:
            return

        self.is_stalling = True
        self.stall_count += 1
        self.current_stall_start_time_sec = current_time_sec
        self.logs.append({
            "action": "STALL_STARTED",
            "event_time": current_time_sec,
            "client_id": self.client_id,
            "video_name": self.video_name,
            "stall_number": self.stall_count,
            "playback_position_sec": self.playback_position_sec,
            "buffer_level_sec": self.buffer_level,
            "total_rebuffer_time_before_stall_sec":self.total_rebuffer_time_sec  
        })
        
            
    def end_stall(self, current_time_sec):

        if not self.is_stalling:
            return 0

        if self.current_stall_start_time_sec is None:
            raise ValueError(
                "Cannot end stall because stall start time is missing."
            )

        stall_duration_sec = (
            current_time_sec
            - self.current_stall_start_time_sec
        )

        if stall_duration_sec < 0:
            raise ValueError(
                "Stall duration cannot be negative."
            )

        self.stall_durations_sec.append(
            stall_duration_sec
        )

        self.total_rebuffer_time_sec += (
            stall_duration_sec
        )

        self.logs.append({
            "action": "STALL_ENDED",
            "event_time": current_time_sec,
            "client_id": self.client_id,
            "video_name": self.video_name,
            "stall_number": self.stall_count,
            "stall_duration_sec": stall_duration_sec,
            "total_rebuffer_time_sec":
                self.total_rebuffer_time_sec,
            "playback_position_sec":
                self.playback_position_sec,
            "buffer_level_sec":
                self.buffer_level
        })

        self.is_stalling = False
        self.current_stall_start_time_sec = None

        return stall_duration_sec

        #   --------------------------------------------------------------------
        

        # agentic

        # explore library: what are the options, how to build shared memory . crewAI.,
        # autogen, langchain(explore)

        
