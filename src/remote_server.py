from src.socket_model import Socket
import glob
import csv
import os
from src.events.segment_received_event import SegmentReceivedEvent
from src.events.mpd_received_event import MPDReceivedEvent
from src.constants import QUALITY_TO_BITRATE


KNOWN_QUALITY_TIER_NAMES = list(QUALITY_TO_BITRATE.keys())

class RemoteServer:
    def __init__(self, server_id,ip_address,port,network_model):
        self.server_id=server_id
        self.ip_address=ip_address
        self.port=port

        # Default/fallback network model, used when a segment request
        # doesn't identify a client with its own registered model (keeps
        # every existing single-client caller working unchanged).
        self.network_model=network_model

        # Per-client network models, for simulating independent network
        # conditions per client. Populated via register_network_model().
        self.network_models = {}

        self.server_logs=[]
        self.video_segments={}

        #remote server owns this socket
        self.remote_server_socket=Socket(
        owner_id = server_id,
        ip_address = ip_address,
        port = port)

        self.edge_servers={}

    def __str__(self):
        return self.remote_server_socket
    
    def load_segments_from_file(self, folder_path):

        files = glob.glob(folder_path + "/*.csv")

        print("Files found:")
        for f in files:
            print(" ", f)

        for filename in files:

            video_name = os.path.basename(filename).replace("_segments.csv", "")
            print(f"\nLoading {video_name}")

            self.video_segments[video_name] = {}

            with open(filename, "r") as file:

                reader = csv.DictReader(file)

                row_count = 0

                for row in reader:
                    row_count += 1
                    print("Row:", row)

                    segment_id = int(row["segment_id"])

                    segment_record = {
                        "duration_sec": int(row["duration_sec"]),
                        "file_name": row["Filename"]
                    }

                    for quality_name in KNOWN_QUALITY_TIER_NAMES:
                        column_name = f"{quality_name}_size"
                        if column_name in row:
                            segment_record[quality_name] = float(
                                row[column_name]
                            )

                    self.video_segments[video_name][segment_id] = (
                        segment_record
                    )

                print(f"Rows read: {row_count}")

        print("\nFinal dictionary:")
        print(self.video_segments)
  

    def handle_segment_request_event(self, request_event):
        """
        Handle a SegmentRequestEvent received from an EdgeServer.

        The RemoteServer:
        1. Validates the request.
        2. Retrieves the requested segment.
        3. Calculates the download time.
        4. Creates a SegmentReceivedEvent.
        """
        
    
       
        current_time = request_event.event_time
        requester_id = request_event.requester_id
        receiver_id = request_event.receiver_id
        request_id=request_event.request_id
        client_id = getattr(request_event, "client_id", None)

        video_name = request_event.video_name
        segment_id = request_event.segment_id
        segment_quality = request_event.segment_quality
        deadline_time = request_event.deadline_time
    

        # Confirm that this request is intended for this RemoteServer.
        if receiver_id != self.server_id:
            raise ValueError(
                f"Request receiver '{receiver_id}' does not match "
                f"RemoteServer '{self.server_id}'."
            )

        # Validate that the requested video exists.
        if video_name not in self.video_segments:
            raise ValueError(f"Video '{video_name}' not found.")

        # Validate that the requested segment exists.
        if segment_id not in self.video_segments[video_name]:
            raise ValueError(
                f"Segment '{segment_id}' not found for video '{video_name}'."
            )

        segment_record = self.video_segments[video_name][segment_id]

        # Validate that the requested quality exists.
        if segment_quality not in segment_record:
            raise ValueError(
                f"Quality '{segment_quality}' is not available "
                f"for segment '{segment_id}'."
            )

        # Extract the requested segment information.
        segment_size = segment_record[segment_quality]
        segment_duration = segment_record["duration_sec"]


        # Use this client's own registered network model if one exists,
        # otherwise fall back to the shared default. This is what lets
        # different clients experience independent bandwidth conditions.
        network_model = self.network_models.get(
            client_id, self.network_model
        )

        # docstring for the full explanation and worked example.
        download_result = network_model.calculate_download_time_variable_bandwidth(
            file_size_kbits=segment_size,
            start_time=current_time
        )

        download_time = download_result["download_time_sec"]
        file_received_time = download_result["file_received_time"]

       
        bandwidth_kbps = download_result["bandwidth_kbps"]

        # The RemoteServer sends the response back to the original requester.
        response_event = SegmentReceivedEvent(
                request_id=request_id,
                requester_id=self.server_id,
                receiver_id=requester_id,
                event_time=file_received_time,
                video_name=video_name,
                segment_id=segment_id,
                segment_quality=segment_quality,
                segment_size=segment_size,
                segment_duration=segment_duration,
                download_time=download_time,
                request_time=current_time,
                deadline_time=deadline_time,
                bandwidth_kbps=bandwidth_kbps,


        )

        self.server_logs.append({
            "action": "SEGMENT_REQUEST_HANDLED",
            "request_time": current_time,
            "requester_id": requester_id,
            "receiver_id": receiver_id,
            "client_id": client_id,
            "video_name": video_name,
            "segment_id": segment_id,
            "segment_quality": segment_quality,
            "segment_size": segment_size,
            "segment_duration": segment_duration,
            "download_time_sec": download_time,
            "file_received_time": file_received_time,
            "deadline_time": deadline_time,
            "request_id":request_id
        })

        return response_event

    def register_edge_server(self, edge_server):
        """
        Register an EdgeServer with this RemoteServer.
        """

        self.edge_servers[edge_server.edge_server_id] = edge_server

        edge_server.remote_server_id = self.server_id

    def register_network_model(self, client_id, network_model):
        """
        Register an independent NetworkModel for a specific client, so
        their segment downloads use their own bandwidth trace instead of
        the shared default self.network_model.
        """

        self.network_models[client_id] = network_model

    def handle_mpd_request_event(self, event):
        """
        Process the MPD request and return video metadata
        to the requesting Edge Server.
        """

        video_name = event.video_name

        print(
            f"[REMOTE SERVER] MPD request received for "
            f"{video_name} from {event.requester_id}"
        )

        if video_name not in self.video_segments:
            raise ValueError(
                f"Video '{video_name}' was not found on "
                f"Remote Server '{self.server_id}'."
            )
        print("Requested video:", video_name)
        print("Remote Server video_segments:")
        print(self.video_segments)
        print("video_data:")
        print(self.video_segments.get(video_name))
        video_data = self.video_segments[video_name]

        if not video_data:
            raise ValueError(
                f"Video '{video_name}' contains no segments."
            )

        first_segment_id = next(iter(video_data))
        first_segment = video_data[first_segment_id]

        # Reports whichever tiers this particular video actually has --
        # 3 for the old video_1/2/3_segments.csv files, 6 for the new
        # _v2 files. Same KNOWN_QUALITY_TIER_NAMES list used when
        # loading the CSV, so the two can never disagree.
        available_qualities = [
            quality_name
            for quality_name in KNOWN_QUALITY_TIER_NAMES
            if quality_name in first_segment
        ]

        segment_duration = first_segment["duration_sec"]
        total_segments = len(video_data)

        mpd_received_event = MPDReceivedEvent(
            event_time=event.event_time,
            requester_id=self.server_id,
            receiver_id=event.requester_id,
            video_name=video_name,
            available_qualities=available_qualities,
            segment_duration=segment_duration,
            total_segments=total_segments,
            request_id=event.request_id
        )

        self.server_logs.append({
            "event": "MPD_RECEIVED_EVENT_CREATED",
            "event_time": event.event_time,
            "video_name": video_name,
            "receiver_id": event.requester_id,
            "available_qualities": available_qualities,
            "segment_duration": segment_duration,
            "total_segments": total_segments
        })

        return mpd_received_event