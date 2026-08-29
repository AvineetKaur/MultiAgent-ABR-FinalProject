"""
simulation_runner.py

Runs one complete single-client Phase 2 streaming simulation.

This first runner intentionally starts after connection and MPD discovery,
because those flows have already been integration-tested. It drives the
segment lifecycle repeatedly:

Client
    -> EdgeServer
        -> cache hit -> Client
        -> cache miss -> RemoteServer -> EdgeServer
                         -> VirtualClient cache -> EdgeServer -> Client

It records one CSV row per requested segment and prints a final summary.

Project location:
    Adaptive_Bitrate_Phase2/simulation_runner.py

Run:
    python3 simulation_runner.py

Optional arguments:
    python3 simulation_runner.py \
        --video video_1 \
        --video-folder dataset/videos \
        --bandwidth-file dataset/bandwidth.csv \
        --output logs/simulation_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from src.client import Client
from src.edge_server import EdgeServer
from src.network_model import NetworkModel
from src.remote_server import RemoteServer
from src.virtual_client import VirtualClient

from src.events.client_segment_received_event import (
    ClientSegmentReceivedEvent,
)
from src.events.segment_request_event import SegmentRequestEvent


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


@dataclass
class SimulationConfig:
    video_name: str = "video_1"
    video_folder: str = "dataset/videos"
    bandwidth_file: str = "dataset/bandwidth/sample1.csv"
    output_file: str = "output/simulation_results.csv"

    client_id: str = "client_1"
    virtual_client_id: str = "virtual_client_1"
    edge_server_id: str = "edge_server_1"
    remote_server_id: str = "remote_server_1"

    client_ip: str = "127.0.0.1"
    virtual_client_ip: str = "127.0.0.1"
    edge_server_ip: str = "127.0.0.1"
    remote_server_ip: str = "127.0.0.1"

    client_port: int = 6000
    virtual_client_port: int = 7000
    edge_server_port: int = 8000
    remote_server_port: int = 9000

    start_time_sec: float = 0.0
    request_gap_sec: float = 0.0
    debug: bool = True


# ---------------------------------------------------------------------
# Per-segment result
# ---------------------------------------------------------------------


@dataclass
class SegmentResult:
    request_id: Any
    segment_id: int
    request_time_sec: float
    received_time_sec: float
    cache_status: str

    selected_quality: Any
    segment_size_kbits: float
    segment_duration_sec: float

    bandwidth_kbps: Optional[float]
    download_time_sec: float
    measured_throughput_kbps: Optional[float]

    buffer_before_sec: float
    buffer_after_sec: float
    playback_position_before_sec: float
    playback_position_after_sec: float

    deadline_time_sec: float
    deadline_missed: bool

    playback_started: bool
    stall_count: int
    total_rebuffer_time_sec: float


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------


class SimulationRunner:
    """Orchestrates one complete single-client video simulation."""

    def __init__(self, config: SimulationConfig):
        self.config = config

        self.network_model: Optional[NetworkModel] = None
        self.remote_server: Optional[RemoteServer] = None
        self.edge_server: Optional[EdgeServer] = None
        self.virtual_client: Optional[VirtualClient] = None
        self.client: Optional[Client] = None

        self.current_time_sec = config.start_time_sec
        self.segment_results: List[SegmentResult] = []

    # -----------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------

    def build_components(self) -> None:
        """Create, connect and initialise all simulator components."""

        self.network_model = NetworkModel()
        self.network_model.load_bandwidth_trace(
            self.config.bandwidth_file
        )

        self.remote_server = RemoteServer(
            server_id=self.config.remote_server_id,
            ip_address=self.config.remote_server_ip,
            port=self.config.remote_server_port,
            network_model=self.network_model,
        )

        self.edge_server = EdgeServer(
            edge_server_id=self.config.edge_server_id,
            ip_address=self.config.edge_server_ip,
            port=self.config.edge_server_port,
        )

        self.virtual_client = VirtualClient(
            virtual_client_id=self.config.virtual_client_id,
            client_id=self.config.client_id,
            edge_server_id=self.config.edge_server_id,
            ip_address=self.config.virtual_client_ip,
            port=self.config.virtual_client_port,
        )

        self.client = Client(
            client_id=self.config.client_id,
            ip_address=self.config.client_ip,
            port=self.config.client_port,
        )

        # Load all video metadata into the RemoteServer.
        self.remote_server.load_segments_from_file(
            self.config.video_folder
        )

        if self.config.video_name not in self.remote_server.video_segments:
            available = sorted(
                self.remote_server.video_segments.keys()
            )
            raise ValueError(
                f"Video '{self.config.video_name}' was not loaded. "
                f"Available videos: {available}"
            )

        video_data = self.remote_server.video_segments[
            self.config.video_name
        ]

        if not video_data:
            raise ValueError(
                f"Video '{self.config.video_name}' contains no segments."
            )

        first_segment = video_data[min(video_data.keys())]

        # Component registration used by the already-tested integration flow.
        self.remote_server.register_edge_server(
            self.edge_server
        )
        self.edge_server.register_virtual_client(
            self.virtual_client
        )

        # Some project versions use direct IDs in addition to registration.
        self.edge_server.remote_server_id = (
            self.config.remote_server_id
        )

        # Connection and MPD flows were already tested. This runner starts
        # from the point immediately after both have completed.
        self.client.connected_to_server = True
        self.client.connected_edge_server_id = (
            self.config.edge_server_id
        )
        self.client.video_name = self.config.video_name

        self.virtual_client.connected_to_edge_server = True
        self.virtual_client.video_name = self.config.video_name
        self.virtual_client.total_segments = len(video_data)
        self.virtual_client.segment_duration = float(
            first_segment["duration_sec"]
        )

        if self.config.debug:
            self.print_setup_summary(video_data)

    def print_setup_summary(
        self,
        video_data: Dict[int, Dict[str, Any]]
    ) -> None:
        print()
        print("=" * 60)
        print("PHASE 2 SIMULATION SETUP")
        print("=" * 60)
        print(f"Video: {self.config.video_name}")
        print(f"Segments: {len(video_data)}")
        print(
            "Qualities:",
            self.virtual_client.available_qualities,
        )
        print(
            "Segment duration:",
            self.virtual_client.segment_duration,
            "sec",
        )
        print(
            "Bandwidth samples:",
            len(self.network_model.bandwidth_trace),
        )
        print("=" * 60)

    # -----------------------------------------------------------------
    # Main simulation
    # -----------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Run every segment of the selected video."""

        if self.client is None:
            self.build_components()

        video_data = self.remote_server.video_segments[
            self.config.video_name
        ]

        for segment_id in sorted(video_data.keys()):
            self.run_one_segment(segment_id)

        summary = self.build_summary()
        self.export_segment_results()
        self.export_summary(summary)
        self.print_summary(summary)

        return summary

    def run_one_segment(self, segment_id: int) -> SegmentResult:
        """Drive one segment through either cache-hit or cache-miss flow."""

        request_time = self.current_time_sec

        buffer_before = float(
            getattr(self.client, "buffer_level", 0)
        )
        playback_before = float(
            getattr(self.client, "playback_position_sec", 0)
        )

        # -------------------------------------------------------------
        # 1. Client -> EdgeServer
        # -------------------------------------------------------------

        client_request = self.client.create_segment_request_event(
            event_time=request_time,
            server_id=self.config.edge_server_id,
            segment_id=segment_id,
        )

        if not isinstance(client_request, SegmentRequestEvent):
            raise TypeError(
                "Client.create_segment_request_event() did not return "
                "a SegmentRequestEvent."
            )

        # -------------------------------------------------------------
        # 2. EdgeServer decides cache hit or cache miss
        # -------------------------------------------------------------

        edge_result = self.edge_server.handle_segment_request_event(
            client_request
        )

        # Cache hit: EdgeServer returns the final client event directly.
        if isinstance(edge_result, ClientSegmentReceivedEvent):
            client_segment_event = edge_result

        # Cache miss: request travels through RemoteServer and cache store.
        elif isinstance(edge_result, SegmentRequestEvent):
            remote_segment_event = (
                self.remote_server.handle_segment_request_event(
                    edge_result
                )
            )

            cache_store_event = (
                self.edge_server.handle_segment_received_event(
                    remote_segment_event
                )
            )

            cache_store_response_event = (
                self.virtual_client.handle_cache_store_event(
                    cache_store_event
                )
            )

            client_segment_event = (
                self.edge_server.handle_cache_store_response_event(
                    cache_store_response_event
                )
            )

        else:
            raise TypeError(
                "EdgeServer.handle_segment_request_event() returned "
                f"unsupported type: {type(edge_result).__name__}"
            )

        if not isinstance(
            client_segment_event,
            ClientSegmentReceivedEvent,
        ):
            raise TypeError(
                "The completed segment flow did not produce a "
                "ClientSegmentReceivedEvent."
            )

        # -------------------------------------------------------------
        # 3. Advance playback while the segment was in transit
        # -------------------------------------------------------------

        received_time = float(
            client_segment_event.event_time
        )

        elapsed_time = max(
            0.0,
            received_time - request_time,
        )

        if elapsed_time > 0:
            self.client.consume_video(
                playback_time=elapsed_time,
                current_time_sec=received_time,
            )

        # -------------------------------------------------------------
        # 4. Client receives segment and updates playback buffer
        # -------------------------------------------------------------

        self.client.handle_segment_received_event(
            client_segment_event
        )

        # -------------------------------------------------------------
        # 5. Record metrics
        # -------------------------------------------------------------

        cache_status = str(
            client_segment_event.cache_status
        )

        download_time = float(
            client_segment_event.download_time
        )

        segment_size = float(
            client_segment_event.segment_size
        )

        measured_throughput = None
        if download_time > 0:
            measured_throughput = (
                segment_size / download_time
            )

        bandwidth = None
        if cache_status == "CACHE_MISS":
            bandwidth = self.network_model.get_bandwidth(
                request_time
            )

        deadline = float(
            client_segment_event.deadline_time
        )

        result = SegmentResult(
            request_id=client_segment_event.request_id,
            segment_id=int(client_segment_event.segment_id),
            request_time_sec=request_time,
            received_time_sec=received_time,
            cache_status=cache_status,
            selected_quality=(
                client_segment_event.segment_quality
            ),
            segment_size_kbits=segment_size,
            segment_duration_sec=float(
                client_segment_event.segment_duration
            ),
            bandwidth_kbps=bandwidth,
            download_time_sec=download_time,
            measured_throughput_kbps=measured_throughput,
            buffer_before_sec=buffer_before,
            buffer_after_sec=float(
                getattr(self.client, "buffer_level", 0)
            ),
            playback_position_before_sec=playback_before,
            playback_position_after_sec=float(
                getattr(
                    self.client,
                    "playback_position_sec",
                    0,
                )
            ),
            deadline_time_sec=deadline,
            deadline_missed=received_time > deadline,
            playback_started=bool(
                getattr(
                    self.client,
                    "playback_started",
                    False,
                )
            ),
            stall_count=int(
                getattr(self.client, "stall_count", 0)
            ),
            total_rebuffer_time_sec=float(
                getattr(
                    self.client,
                    "total_rebuffer_time_sec",
                    0,
                )
            ),
        )

        self.segment_results.append(result)

        # The next request starts when this segment has arrived.
        self.current_time_sec = (
            received_time + self.config.request_gap_sec
        )

        if self.config.debug:
            self.print_segment_result(result)

        return result

    def print_segment_result(self, result: SegmentResult) -> None:
        print()
        print("-" * 60)
        print(f"SEGMENT {result.segment_id}")
        print("-" * 60)
        print(f"Request ID:        {result.request_id}")
        print(f"Cache status:      {result.cache_status}")
        print(f"Quality:           {result.selected_quality}")
        print(f"Request time:      {result.request_time_sec:.3f}")
        print(f"Received time:     {result.received_time_sec:.3f}")
        print(f"Download time:     {result.download_time_sec:.3f}")
        print(f"Buffer before:     {result.buffer_before_sec:.3f}")
        print(f"Buffer after:      {result.buffer_after_sec:.3f}")
        print(
            f"Playback position: "
            f"{result.playback_position_after_sec:.3f}"
        )
        print(f"Deadline missed:   {result.deadline_missed}")

    # -----------------------------------------------------------------
    # Metrics
    # -----------------------------------------------------------------

    @staticmethod
    def quality_to_number(value: Any) -> Optional[float]:
        """
        Convert either a numeric bitrate or a name such as QualityRate2
        into a number suitable for averaging.

        For named qualities, this returns the quality level (1, 2, 3).
        """
        if isinstance(value, (int, float)):
            return float(value)

        text = str(value)

        try:
            return float(text)
        except ValueError:
            pass

        digits = "".join(character for character in text if character.isdigit())
        return float(digits) if digits else None

    def build_summary(self) -> Dict[str, Any]:
        if not self.segment_results:
            raise RuntimeError(
                "Cannot build a summary before any segments are processed."
            )

        cache_hits = sum(
            row.cache_status == "CACHE_HIT"
            for row in self.segment_results
        )
        cache_misses = sum(
            row.cache_status == "CACHE_MISS"
            for row in self.segment_results
        )

        throughputs = [
            row.measured_throughput_kbps
            for row in self.segment_results
            if row.measured_throughput_kbps is not None
        ]

        quality_values = [
            self.quality_to_number(row.selected_quality)
            for row in self.segment_results
        ]
        quality_values = [
            value
            for value in quality_values
            if value is not None
        ]

        total_segments = len(self.segment_results)

        first_playback_log = next(
            (
                log
                for log in self.client.logs
                if log.get("action") == "PLAYBACK_STARTED"
            ),
            None,
        )

        startup_delay = None
        if first_playback_log is not None:
            startup_delay = (
                float(first_playback_log["event_time"])
                - self.config.start_time_sec
            )

        return {
            "video_name": self.config.video_name,
            "total_segments": total_segments,
            "simulation_completion_time_sec":
                self.current_time_sec,
            "startup_delay_sec": startup_delay,
            "final_buffer_level_sec": float(
                getattr(self.client, "buffer_level", 0)
            ),
            "playback_position_sec": float(
                getattr(
                    self.client,
                    "playback_position_sec",
                    0,
                )
            ),
            "playback_started": bool(
                getattr(
                    self.client,
                    "playback_started",
                    False,
                )
            ),
            "stall_count": int(
                getattr(self.client, "stall_count", 0)
            ),
            "total_rebuffer_time_sec": float(
                getattr(
                    self.client,
                    "total_rebuffer_time_sec",
                    0,
                )
            ),
            "deadline_miss_count": sum(
                row.deadline_missed
                for row in self.segment_results
            ),
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_ratio": (
                cache_hits / total_segments
            ),
            "cache_miss_ratio": (
                cache_misses / total_segments
            ),
            "average_download_time_sec": mean(
                row.download_time_sec
                for row in self.segment_results
            ),
            "average_measured_throughput_kbps": (
                mean(throughputs)
                if throughputs
                else None
            ),
            "average_selected_quality": (
                mean(quality_values)
                if quality_values
                else None
            ),
            "quality_switch_count": int(
                getattr(
                    self.virtual_client,
                    "quality_switch_count",
                    0,
                )
            ),
            "upward_switch_count": int(
                getattr(
                    self.virtual_client,
                    "upward_switch_count",
                    0,
                )
            ),
            "downward_switch_count": int(
                getattr(
                    self.virtual_client,
                    "downward_switch_count",
                    0,
                )
            ),
            "cached_segment_count": len(
                self.virtual_client.cached_segments
            ),
            "pending_request_count": len(
                self.edge_server.pending_requests
            ),
        }

    # -----------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------

    def export_segment_results(self) -> None:
        output_path = Path(self.config.output_file)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        rows = [
            asdict(result)
            for result in self.segment_results
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

        if self.config.debug:
            print(f"\nSegment CSV written to: {output_path}")

    def export_summary(self, summary: Dict[str, Any]) -> None:
        output_path = Path(self.config.output_file)
        summary_path = output_path.with_name(
            f"{output_path.stem}_summary.json"
        )

        with summary_path.open(
            "w",
            encoding="utf-8",
        ) as json_file:
            json.dump(
                summary,
                json_file,
                indent=2,
            )

        if self.config.debug:
            print(f"Summary JSON written to: {summary_path}")

    @staticmethod
    def print_summary(summary: Dict[str, Any]) -> None:
        print()
        print("=" * 60)
        print("SIMULATION SUMMARY")
        print("=" * 60)

        for key, value in summary.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        print("=" * 60)


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Phase 2 adaptive bitrate simulation."
        )
    )

    parser.add_argument(
        "--video",
        default="video_1",
        help="Video name, for example video_1.",
    )
    parser.add_argument(
        "--video-folder",
        default="dataset/videos",
        help="Folder containing *_segments.csv files.",
    )
    parser.add_argument(
        "--bandwidth-file",
        default="dataset/bandwidth/sample1.csv",
        help="CSV containing time_sec,bandwidth_kbps.",
    )
    parser.add_argument(
        "--output",
        default="output/simulation_results.csv",
        help="Destination per-segment CSV file.",
    )
    parser.add_argument(
        "--request-gap",
        type=float,
        default=0.0,
        help="Optional delay between segment requests.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-segment output.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = SimulationConfig(
        video_name=args.video,
        video_folder=args.video_folder,
        bandwidth_file=args.bandwidth_file,
        output_file=args.output,
        request_gap_sec=args.request_gap,
        debug=not args.quiet,
    )

    runner = SimulationRunner(config)
    runner.run()


if __name__ == "__main__":
    main()
